package main

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestTheQueueIsReadAsNodeJobs(t *testing.T) {
	jobs := parseQueue("901|RUNNING|1:05:30\n902|PENDING|0:00\n\nnoise\n")
	want := []NodeJob{{ID: "901", State: "RUNNING", Minutes: 65}, {ID: "902", State: "PENDING"}}
	if !reflect.DeepEqual(jobs, want) {
		t.Fatalf("%v", jobs)
	}
	if !jobs[0].Running() || jobs[0].Pending() || !jobs[1].Pending() {
		t.Fatal("the states are misread")
	}
}

func TestElapsedTimeInMinutes(t *testing.T) {
	for elapsed, want := range map[string]int{"0:59": 0, "12:07": 12, "3:50:00": 230, "1-02:03:04": 1563, "INVALID": 0} {
		if got := minutes(elapsed); got != want {
			t.Errorf("%s is %d minutes, want %d", elapsed, got, want)
		}
	}
}

func installed(t *testing.T) *Spur {
	root := t.TempDir()
	for _, script := range []string{"run-node.sh", "run-card.sh"} {
		os.WriteFile(filepath.Join(root, script), nil, 0o700)
	}
	return &Spur{Root: root, Node: Node{
		Account: "acct", QOS: "qos", Partition: "part", GPUs: "mi355x:8", Cards: 8, CPUs: 64, Memory: "512G",
		Minutes: 720, AcceptMinutes: 230, IdleMinutes: 20, Count: 1,
	}}
}

func TestANodeJobRunsTheInstalledScriptWithNothingOfTheAccountsEnvironment(t *testing.T) {
	spur := installed(t)
	args, err := spur.submitArgs()
	if err != nil {
		t.Fatal(err)
	}
	line := strings.Join(args, " ")
	for _, part := range []string{
		"submit --parsable -A acct -q qos -p part -N 1 -c 64 --mem 512G --gpus-per-node=mi355x:8 -t 12:00:00",
		"-J shepherd-runners --export=NONE",
	} {
		if !strings.Contains(line, part) {
			t.Errorf("%q lacks %q", line, part)
		}
	}
	want := "exec env -i PATH=/usr/local/bin:/usr/bin:/bin SHEPHERD='" + spur.Root +
		"' CARDS=8 IDLE_MINUTES=20 ACCEPT_MINUTES=230 MINUTES=720 SLURM_JOB_ID=\"$SLURM_JOB_ID\" /usr/bin/bash '" +
		spur.Root + "/run-node.sh'"
	if args[len(args)-2] != "--wrap" || args[len(args)-1] != want {
		t.Fatalf("the wrap is %q", args[len(args)-1])
	}
	if strings.Contains(line, "-x ") {
		t.Fatal("nodes are excluded though none is listed")
	}
}

func TestExcludedNodesAreAListOfNodesOrNothingIsSubmitted(t *testing.T) {
	spur := installed(t)
	os.WriteFile(filepath.Join(spur.Root, "exclude"), []byte("node-[1-3],node-9\n"), 0o600)
	args, err := spur.submitArgs()
	if err != nil || !strings.Contains(strings.Join(args, " "), "-x node-[1-3],node-9 ") {
		t.Fatalf("%v %v", args, err)
	}
	os.WriteFile(filepath.Join(spur.Root, "exclude"), []byte("node-1 --wrap id\n"), 0o600)
	if _, err := spur.submitArgs(); err == nil {
		t.Fatal("a line that is not a list of nodes was taken")
	}
}

func TestNothingIsSubmittedWithoutTheNodeScripts(t *testing.T) {
	spur := installed(t)
	os.Remove(filepath.Join(spur.Root, "run-card.sh"))
	if _, err := spur.submitArgs(); err == nil || !strings.Contains(err.Error(), "run-card.sh is not installed") {
		t.Fatalf("%v", err)
	}
}

func TestTheNodeIsReadFromTheFrontMatter(t *testing.T) {
	node, err := readNode("../../RESOURCES.md")
	if err != nil {
		t.Fatal(err)
	}
	if node.Cards != 8 || node.Count != 1 || node.Account == "" || node.AcceptMinutes >= node.Minutes {
		t.Fatalf("%+v", node)
	}
}
