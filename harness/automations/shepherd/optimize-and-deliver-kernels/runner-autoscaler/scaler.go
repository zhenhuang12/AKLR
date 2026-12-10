package main

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/actions/scaleset"
)

// Runners registers one-time runners with GitHub and removes them.
type Runners interface {
	Register(ctx context.Context, name string) (registration string, err error)
	Remove(ctx context.Context, name string) error
}

// Jobs takes the jobs GitHub offers the scale set.
type Jobs interface {
	AcquireJobs(ctx context.Context, requestIDs []int64) ([]int64, error)
}

// Nodes are the node jobs on Spur.
type Nodes interface {
	Jobs() ([]NodeJob, error)
	Submit() (string, error)
}

// Scaler keeps as many runners as GitHub has jobs for the scale set. A runner is a registration: a file
// in Waiting until a node's card claims it by moving it to Claimed/<node job>, where it stays until the
// runner ends and the card puts a dot before its name. So the folders say how many runners there are, and
// the Scaler remembers only the job count.
type Scaler struct {
	Name     string
	Runners  Runners
	Jobs     Jobs
	Nodes    Nodes
	Node     Node
	Waiting  string
	Claimed  string
	Capacity func(runners int) // tells GitHub how many jobs the scale set takes
	Logger   *slog.Logger

	assigned int
}

// Scale is called by the listener once per poll, with a nil message when nothing happened.
func (s *Scaler) Scale(ctx context.Context, message *scaleset.RunnerScaleSetMessage) error {
	if message != nil {
		if len(message.JobAvailableMessages) > 0 {
			ids := make([]int64, 0, len(message.JobAvailableMessages))
			for _, job := range message.JobAvailableMessages {
				ids = append(ids, job.RunnerRequestID)
			}
			if _, err := s.Jobs.AcquireJobs(ctx, ids); err != nil {
				return fmt.Errorf("jobs could not be acquired: %w", err)
			}
		}
		if message.Statistics != nil {
			s.assigned = message.Statistics.TotalAssignedJobs
		}
	}
	if err := s.reconcile(ctx); err != nil {
		s.Logger.Error("the runners could not be reconciled; the next poll tries again", "error", err)
	}
	return nil
}

func (s *Scaler) reconcile(ctx context.Context) error {
	for _, folder := range []string{s.Waiting, s.Claimed} {
		if err := os.MkdirAll(folder, 0o700); err != nil {
			return err
		}
	}
	nodes, err := s.Nodes.Jobs()
	if err != nil {
		return err
	}
	running := map[string]NodeJob{}
	accepting, pending := 0, 0
	for _, node := range nodes {
		switch {
		case node.Pending():
			pending++
		case node.Running():
			running[node.ID] = node
			if node.Minutes < s.Node.AcceptMinutes {
				accepting++
			}
		}
	}

	// claimed/<node job>/<name> is a runner on that node; .<name> is one that ended.
	claimed, free, draining := 0, 0, 0
	for _, job := range names(s.Claimed) {
		folder := filepath.Join(s.Claimed, job)
		for _, name := range hidden(folder) {
			s.drop(ctx, strings.TrimPrefix(name, "."), filepath.Join(folder, name), "it ended")
		}
		node, alive := running[job]
		switch {
		case !alive:
			for _, name := range names(folder) {
				s.drop(ctx, name, filepath.Join(folder, name), "its node is gone")
			}
			os.Remove(folder) // it stays while a runner of it could not be removed
		case node.Minutes < s.Node.AcceptMinutes:
			held := len(names(folder))
			claimed += held
			free -= held
		default:
			// The node takes no new campaign: its idle runners go, and GitHub refuses to remove a busy one.
			for _, name := range names(folder) {
				if s.Runners.Remove(ctx, name) == nil {
					os.Remove(filepath.Join(folder, name))
					s.Logger.Info("removed a runner", "name", name, "why", "its node takes no new campaign")
				}
			}
			held := len(names(folder))
			claimed += held
			draining += held
		}
	}
	free += accepting * s.Node.Cards

	// A registration that was being written or withdrawn when this program stopped, or could not be removed.
	for _, name := range hidden(s.Waiting) {
		s.drop(ctx, strings.TrimPrefix(name, "."), filepath.Join(s.Waiting, name), "left half-written")
	}

	// The campaigns that run on nodes which take no new one do not use up the nodes that do.
	capacity := s.Node.Cards*s.Node.Count + draining
	if s.Capacity != nil {
		s.Capacity(capacity)
	}
	waiting := names(s.Waiting)
	want := min(s.assigned, capacity)
	for claimed+len(waiting) > want && len(waiting) > 0 {
		name := waiting[len(waiting)-1]
		waiting = waiting[:len(waiting)-1]
		aside := filepath.Join(s.Waiting, "."+name)
		if os.Rename(filepath.Join(s.Waiting, name), aside) != nil {
			claimed++ // a card claimed it meanwhile
			continue
		}
		s.drop(ctx, name, aside, "no job waits for it")
	}
	for claimed+len(waiting) < want {
		name, err := s.register(ctx)
		if err != nil {
			return err
		}
		waiting = append(waiting, name)
	}

	if len(waiting) > free && pending == 0 && accepting < s.Node.Count {
		job, err := s.Nodes.Submit()
		if err != nil {
			return err
		}
		s.Logger.Info("asked Spur for a node", "job", job, "waiting", len(waiting))
	}
	return nil
}

func (s *Scaler) register(ctx context.Context) (string, error) {
	suffix := make([]byte, 4)
	if _, err := rand.Read(suffix); err != nil {
		return "", err
	}
	name := s.Name + "-" + hex.EncodeToString(suffix)
	registration, err := s.Runners.Register(ctx, name)
	if err != nil {
		return "", fmt.Errorf("no registration: %w", err)
	}
	fresh := filepath.Join(s.Waiting, "."+name)
	if err := os.WriteFile(fresh, []byte(registration), 0o600); err != nil {
		return "", err
	}
	if err := os.Rename(fresh, filepath.Join(s.Waiting, name)); err != nil {
		return "", err
	}
	s.Logger.Info("registered a runner", "name", name)
	return name, nil
}

// drop removes a runner from GitHub and then its registration's file. The file stays when GitHub does not
// remove the runner, so the next poll tries again.
func (s *Scaler) drop(ctx context.Context, name, file, why string) {
	if err := s.Runners.Remove(ctx, name); err != nil {
		s.Logger.Warn("a runner could not be removed from GitHub", "name", name, "error", err)
		return
	}
	os.Remove(file)
	s.Logger.Info("removed a runner", "name", name, "why", why)
}

// names are the entries of a folder that do not start with a dot, sorted; hidden are those that do.
func names(folder string) []string  { return entries(folder, false) }
func hidden(folder string) []string { return entries(folder, true) }

func entries(folder string, dot bool) []string {
	found, _ := os.ReadDir(folder)
	var listed []string
	for _, entry := range found {
		if strings.HasPrefix(entry.Name(), ".") == dot {
			listed = append(listed, entry.Name())
		}
	}
	sort.Strings(listed)
	return listed
}
