package main

import (
	"fmt"
	"os"
	"os/exec"
	"os/user"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

// JobName is the name of the node jobs, by which they are found in Spur's queue.
const JobName = "shepherd-runners"

// NodeJob is one node job in Spur's queue.
type NodeJob struct {
	ID      string
	State   string
	Minutes int // how long it has run
}

func (j NodeJob) Pending() bool { return j.State == "PENDING" || j.State == "CONFIGURING" }
func (j NodeJob) Running() bool { return j.State == "RUNNING" }

// Spur asks for whole nodes that run run-node.sh, and lists the ones in the queue.
type Spur struct {
	Node Node
	Root string // the folder with run-node.sh, run-card.sh, the registrations and the logs
}

func (s *Spur) Jobs() ([]NodeJob, error) {
	account, err := user.Current()
	if err != nil {
		return nil, err
	}
	out, err := exec.Command("squeue", "-h", "-u", account.Username, "-n", JobName, "-o", "%i|%T|%M").Output()
	if err != nil {
		return nil, fmt.Errorf("squeue failed: %w", err)
	}
	return parseQueue(string(out)), nil
}

func parseQueue(out string) []NodeJob {
	var jobs []NodeJob
	for _, line := range strings.Split(out, "\n") {
		fields := strings.Split(strings.TrimSpace(line), "|")
		if len(fields) != 3 || fields[0] == "" {
			continue
		}
		jobs = append(jobs, NodeJob{ID: fields[0], State: fields[1], Minutes: minutes(fields[2])})
	}
	return jobs
}

// minutes of squeue's elapsed time: M:SS, H:MM:SS or D-HH:MM:SS.
func minutes(elapsed string) int {
	days, clock := "0", elapsed
	if before, after, found := strings.Cut(elapsed, "-"); found {
		days, clock = before, after
	}
	parts := strings.Split(clock, ":")
	number := func(text string) int { n, _ := strconv.Atoi(text); return n }
	switch len(parts) {
	case 3:
		return number(days)*1440 + number(parts[0])*60 + number(parts[1])
	case 2:
		return number(days)*1440 + number(parts[0])
	}
	return 0
}

var nodeList = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9,\[\]-]{0,400}$`)

func (s *Spur) Submit() (string, error) {
	args, err := s.submitArgs()
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(filepath.Join(s.Root, "logs"), 0o700); err != nil {
		return "", err
	}
	out, err := exec.Command("spur", args...).CombinedOutput()
	job := strings.TrimSpace(string(out))
	if _, numeric := strconv.Atoi(job); err != nil || numeric != nil {
		return "", fmt.Errorf("spur did not take the node job: %s", job)
	}
	return job, nil
}

// submitArgs is the spur command line of one node job. The job's environment is only what is named here.
func (s *Spur) submitArgs() ([]string, error) {
	for _, script := range []string{"run-node.sh", "run-card.sh"} {
		if _, err := os.Stat(filepath.Join(s.Root, script)); err != nil {
			return nil, fmt.Errorf("%s is not installed in %s", script, s.Root)
		}
	}
	node := s.Node
	wrap := fmt.Sprintf(
		`exec env -i PATH=/usr/local/bin:/usr/bin:/bin SHEPHERD=%s CARDS=%d IDLE_MINUTES=%d ACCEPT_MINUTES=%d MINUTES=%d SLURM_JOB_ID="$SLURM_JOB_ID" /usr/bin/bash %s`,
		quote(s.Root), node.Cards, node.IdleMinutes, node.AcceptMinutes, node.Minutes, quote(filepath.Join(s.Root, "run-node.sh")),
	)
	args := []string{
		"submit", "--parsable", "-A", node.Account, "-q", node.QOS, "-p", node.Partition,
		"-N", "1", "-c", strconv.Itoa(node.CPUs), "--mem", node.Memory, "--gpus-per-node=" + node.GPUs,
		"-t", fmt.Sprintf("%d:%02d:00", node.Minutes/60, node.Minutes%60),
	}
	if excluded, err := os.ReadFile(filepath.Join(s.Root, "exclude")); err == nil {
		if list := strings.TrimSpace(string(excluded)); list != "" {
			if !nodeList.MatchString(list) {
				return nil, fmt.Errorf("%s/exclude is not a list of nodes", s.Root)
			}
			args = append(args, "-x", list)
		}
	}
	return append(args,
		"-J", JobName, "--export=NONE", "--chdir", s.Root,
		"--output", filepath.Join(s.Root, "logs", "node-%j.log"), "--wrap", wrap,
	), nil
}

func quote(text string) string { return "'" + strings.ReplaceAll(text, "'", `'\''`) + "'" }
