// runner-autoscaler keeps one runner per waiting campaign on Spur nodes. It listens to a GitHub runner
// scale set (github.com/actions/scaleset), registers a one-time runner for each job GitHub assigns to it,
// and holds a node while runners wait for one. run-node.sh on the node starts the runners.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"

	"github.com/actions/scaleset"
	"github.com/actions/scaleset/listener"
)

func main() {
	home, _ := os.UserHomeDir()
	url := flag.String("url", "", "where the scale set is registered: https://github.com/<owner>/<repo> or https://github.com/<org>")
	name := flag.String("name", "shepherd-campaign", "the scale set's name, which is the label of the campaign's runs-on")
	group := flag.String("runner-group", scaleset.DefaultRunnerGroup, "the runner group of the scale set")
	config := flag.String("config", "", "RESOURCES.md, whose front matter has the node")
	root := flag.String("home", filepath.Join(home, ".shepherd"), "the folder the nodes share, with run-node.sh and the registrations")
	flag.Parse()
	logger := slog.New(slog.NewTextHandler(os.Stderr, nil))
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()
	if err := run(ctx, logger, *url, *name, *group, *config, *root); err != nil && !errors.Is(err, context.Canceled) {
		logger.Error("stopped", "error", err)
		os.Exit(1)
	}
}

func run(ctx context.Context, logger *slog.Logger, url, name, group, config, root string) error {
	if url == "" || config == "" {
		return errors.New("-url and -config are required")
	}
	node, err := readNode(config)
	if err != nil {
		return err
	}
	client, err := newClient(url)
	if err != nil {
		return err
	}
	scaleSet, err := scaleSetOf(ctx, client, name, group)
	if err != nil {
		return err
	}
	client.SetSystemInfo(systemInfo(scaleSet.ID))
	owner, _ := os.Hostname()
	session, err := client.MessageSessionClient(ctx, scaleSet.ID, owner)
	if err != nil {
		return fmt.Errorf("no message session: %w", err)
	}
	defer session.Close(context.Background())

	capacity := node.Cards * node.Count
	listening, err := listener.New(session, listener.Config{ScaleSetID: scaleSet.ID, MaxRunners: capacity, Logger: logger})
	if err != nil {
		return err
	}
	scaler := &Scaler{
		Name:     name,
		Runners:  scaleSetRunners{client: client, scaleSetID: scaleSet.ID},
		Jobs:     session,
		Nodes:    &Spur{Node: node, Root: root},
		Node:     node,
		Waiting:  filepath.Join(root, "registrations", "waiting"),
		Claimed:  filepath.Join(root, "registrations", "claimed"),
		Capacity: listening.SetMaxRunners,
		Logger:   logger,
	}
	logger.Info("listening", "scaleSet", name, "id", scaleSet.ID, "runnerGroup", group, "capacity", capacity)
	return listening.Run(ctx, scaler)
}

// Node is RESOURCES.md's node: what Spur is asked for, and how long a node takes campaigns.
type Node struct {
	Account       string `json:"account"`
	QOS           string `json:"qos"`
	Partition     string `json:"partition"`
	GPUs          string `json:"gpus"`
	Cards         int    `json:"cards"`
	CPUs          int    `json:"cpus"`
	Memory        string `json:"memory"`
	Minutes       int    `json:"minutes"`
	AcceptMinutes int    `json:"accept_minutes"`
	IdleMinutes   int    `json:"idle_minutes"`
	Count         int    `json:"count"`
}

func readNode(path string) (Node, error) {
	var config struct {
		Node Node `json:"node"`
	}
	text, err := os.ReadFile(path)
	if err != nil {
		return Node{}, err
	}
	front, _, found := strings.Cut(strings.TrimPrefix(string(text), "---\n"), "\n---\n")
	if !found {
		return Node{}, fmt.Errorf("%s has no front matter", path)
	}
	if err := json.Unmarshal([]byte(front), &config); err != nil {
		return Node{}, fmt.Errorf("%s: %w", path, err)
	}
	node := config.Node
	if node.Cards < 1 || node.Count < 1 || node.Minutes < 1 || node.AcceptMinutes < 1 || node.IdleMinutes < 1 || node.CPUs < 1 {
		return Node{}, fmt.Errorf("%s: node needs cards, count, cpus, minutes, accept_minutes and idle_minutes", path)
	}
	return node, nil
}

// newClient signs in as the GitHub App when its three values are set, and with GITHUB_TOKEN otherwise.
func newClient(url string) (*scaleset.Client, error) {
	if id := os.Getenv("SHEPHERD_APP_CLIENT_ID"); id != "" {
		installation, err := strconv.ParseInt(os.Getenv("SHEPHERD_APP_INSTALLATION_ID"), 10, 64)
		if err != nil {
			return nil, fmt.Errorf("SHEPHERD_APP_INSTALLATION_ID: %w", err)
		}
		key, err := os.ReadFile(os.Getenv("SHEPHERD_APP_PRIVATE_KEY_FILE"))
		if err != nil {
			return nil, fmt.Errorf("SHEPHERD_APP_PRIVATE_KEY_FILE: %w", err)
		}
		return scaleset.NewClientWithGitHubApp(scaleset.ClientWithGitHubAppConfig{
			GitHubConfigURL: url,
			GitHubAppAuth:   scaleset.GitHubAppAuth{ClientID: id, InstallationID: installation, PrivateKey: string(key)},
			SystemInfo:      systemInfo(0),
		})
	}
	token := os.Getenv("GITHUB_TOKEN")
	if token == "" {
		return nil, errors.New("no credential: set the App's SHEPHERD_APP_* values, or GITHUB_TOKEN")
	}
	return scaleset.NewClientWithPersonalAccessToken(scaleset.NewClientWithPersonalAccessTokenConfig{
		GitHubConfigURL: url, PersonalAccessToken: token, SystemInfo: systemInfo(0),
	})
}

func systemInfo(scaleSetID int) scaleset.SystemInfo {
	return scaleset.SystemInfo{System: "shepherd", Subsystem: "runner-autoscaler", Version: "1", CommitSHA: "NA", ScaleSetID: scaleSetID}
}

// scaleSetOf is the scale set of that name in the runner group, made when the group has none. It stays
// when this program ends, so campaigns queue for it meanwhile.
func scaleSetOf(ctx context.Context, client *scaleset.Client, name, group string) (*scaleset.RunnerScaleSet, error) {
	groupID := 1
	if group != scaleset.DefaultRunnerGroup {
		found, err := client.GetRunnerGroupByName(ctx, group)
		if err != nil {
			return nil, fmt.Errorf("no runner group %q: %w", group, err)
		}
		groupID = found.ID
	}
	found, err := client.GetRunnerScaleSet(ctx, groupID, name)
	if err != nil {
		return nil, fmt.Errorf("the scale set %q could not be read: %w", name, err)
	}
	if found != nil {
		return found, nil
	}
	made, err := client.CreateRunnerScaleSet(ctx, &scaleset.RunnerScaleSet{
		Name:          name,
		RunnerGroupID: groupID,
		Labels:        []scaleset.Label{{Name: name}},
		RunnerSetting: scaleset.RunnerSetting{DisableUpdate: true},
	})
	if err != nil {
		return nil, fmt.Errorf("the scale set %q could not be made: %w", name, err)
	}
	return made, nil
}

// scaleSetRunners registers and removes the scale set's one-time runners.
type scaleSetRunners struct {
	client     *scaleset.Client
	scaleSetID int
}

func (r scaleSetRunners) Register(ctx context.Context, name string) (string, error) {
	made, err := r.client.GenerateJitRunnerConfig(ctx, &scaleset.RunnerScaleSetJitRunnerSetting{Name: name}, r.scaleSetID)
	if err != nil {
		return "", err
	}
	return made.EncodedJITConfig, nil
}

func (r scaleSetRunners) Remove(ctx context.Context, name string) error {
	found, err := r.client.GetRunnerByName(ctx, name)
	if err != nil || found == nil {
		return err
	}
	return r.client.RemoveRunner(ctx, int64(found.ID))
}
