package main

import (
	"context"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/actions/scaleset"
)

type fakeRunners struct {
	registered int
	removed    []string
	busy       map[string]bool
}

func (f *fakeRunners) Register(_ context.Context, name string) (string, error) {
	f.registered++
	return "registration of " + name, nil
}

func (f *fakeRunners) Remove(_ context.Context, name string) error {
	if f.busy[name] {
		return scaleset.JobStillRunningError
	}
	f.removed = append(f.removed, name)
	return nil
}

type fakeJobs struct{ acquired []int64 }

func (f *fakeJobs) AcquireJobs(_ context.Context, ids []int64) ([]int64, error) {
	f.acquired = append(f.acquired, ids...)
	return ids, nil
}

type fakeNodes struct {
	jobs      []NodeJob
	submitted int
}

func (f *fakeNodes) Jobs() ([]NodeJob, error) { return f.jobs, nil }
func (f *fakeNodes) Submit() (string, error) {
	f.submitted++
	return fmt.Sprint(900 + f.submitted), nil
}

type bench struct {
	*Scaler
	runners *fakeRunners
	jobs    *fakeJobs
	nodes   *fakeNodes
}

func newBench(t *testing.T, queue ...NodeJob) bench {
	root := t.TempDir()
	runners, jobs, nodes := &fakeRunners{}, &fakeJobs{}, &fakeNodes{jobs: queue}
	return bench{
		Scaler: &Scaler{
			Name: "shepherd-campaign", Runners: runners, Jobs: jobs, Nodes: nodes,
			Node:    Node{Cards: 2, Count: 1, AcceptMinutes: 230},
			Waiting: filepath.Join(root, "waiting"), Claimed: filepath.Join(root, "claimed"),
			Logger: slog.New(slog.DiscardHandler),
		},
		runners: runners, jobs: jobs, nodes: nodes,
	}
}

func (b bench) assigned(t *testing.T, count int) {
	t.Helper()
	message := &scaleset.RunnerScaleSetMessage{Statistics: &scaleset.RunnerScaleSetStatistic{TotalAssignedJobs: count}}
	if err := b.Scale(context.Background(), message); err != nil {
		t.Fatal(err)
	}
}

// claim does what a card does: it moves waiting registrations to the node job's folder.
func (b bench) claim(t *testing.T, job string, count int) []string {
	t.Helper()
	folder := filepath.Join(b.Claimed, job)
	if err := os.MkdirAll(folder, 0o700); err != nil {
		t.Fatal(err)
	}
	taken := names(b.Waiting)[:count]
	for _, name := range taken {
		if err := os.Rename(filepath.Join(b.Waiting, name), filepath.Join(folder, name)); err != nil {
			t.Fatal(err)
		}
	}
	return taken
}

func TestAJobThatWaitsGetsARegistrationAndANode(t *testing.T) {
	b := newBench(t)
	b.assigned(t, 1)
	waiting := names(b.Waiting)
	if len(waiting) != 1 || b.nodes.submitted != 1 {
		t.Fatalf("waiting %v, submitted %d", waiting, b.nodes.submitted)
	}
	text, _ := os.ReadFile(filepath.Join(b.Waiting, waiting[0]))
	if string(text) != "registration of "+waiting[0] {
		t.Fatalf("the file holds %q", text)
	}
	info, _ := os.Stat(filepath.Join(b.Waiting, waiting[0]))
	if info.Mode().Perm() != 0o600 {
		t.Fatalf("the registration's mode is %v", info.Mode().Perm())
	}
}

func TestTheJobsGitHubOffersAreAcquired(t *testing.T) {
	b := newBench(t)
	message := &scaleset.RunnerScaleSetMessage{
		Statistics:           &scaleset.RunnerScaleSetStatistic{},
		JobAvailableMessages: []*scaleset.JobAvailable{{}, {}},
	}
	message.JobAvailableMessages[0].RunnerRequestID = 7
	message.JobAvailableMessages[1].RunnerRequestID = 8
	if err := b.Scale(context.Background(), message); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(b.jobs.acquired, []int64{7, 8}) {
		t.Fatalf("acquired %v", b.jobs.acquired)
	}
}

func TestAPollWithoutNewsKeepsTheLastCount(t *testing.T) {
	b := newBench(t, NodeJob{ID: "901", State: "PENDING"})
	b.assigned(t, 2)
	if err := b.Scale(context.Background(), nil); err != nil {
		t.Fatal(err)
	}
	if len(names(b.Waiting)) != 2 || b.runners.registered != 2 {
		t.Fatalf("waiting %v, registered %d", names(b.Waiting), b.runners.registered)
	}
}

func TestANodeThatIsPendingIsNotAskedForTwice(t *testing.T) {
	b := newBench(t, NodeJob{ID: "901", State: "PENDING"})
	b.assigned(t, 2)
	if b.nodes.submitted != 0 {
		t.Fatalf("submitted %d", b.nodes.submitted)
	}
}

func TestARunningNodeWithFreeCardsIsEnough(t *testing.T) {
	b := newBench(t, NodeJob{ID: "901", State: "RUNNING", Minutes: 5})
	b.assigned(t, 1)
	b.claim(t, "901", 1)
	b.assigned(t, 2)
	if b.nodes.submitted != 0 || len(names(b.Waiting)) != 1 {
		t.Fatalf("submitted %d, waiting %v", b.nodes.submitted, names(b.Waiting))
	}
}

func TestThereAreNeverMoreRunnersThanCards(t *testing.T) {
	b := newBench(t, NodeJob{ID: "901", State: "RUNNING", Minutes: 5})
	b.assigned(t, 5)
	if len(names(b.Waiting)) != 2 || b.nodes.submitted != 0 {
		t.Fatalf("waiting %v, submitted %d", names(b.Waiting), b.nodes.submitted)
	}
}

func TestANodeThatTakesNoNewCampaignIsFollowedByAnother(t *testing.T) {
	b := newBench(t, NodeJob{ID: "901", State: "RUNNING", Minutes: 230})
	b.assigned(t, 1)
	if b.nodes.submitted != 1 {
		t.Fatalf("submitted %d", b.nodes.submitted)
	}
}

func TestARegistrationNoJobWaitsForIsWithdrawn(t *testing.T) {
	b := newBench(t, NodeJob{ID: "901", State: "PENDING"})
	b.assigned(t, 2)
	waiting := names(b.Waiting)
	b.assigned(t, 1)
	if !reflect.DeepEqual(names(b.Waiting), waiting[:1]) || !reflect.DeepEqual(b.runners.removed, waiting[1:]) {
		t.Fatalf("waiting %v, removed %v", names(b.Waiting), b.runners.removed)
	}
	if len(hidden(b.Waiting)) != 0 {
		t.Fatalf("left behind %v", hidden(b.Waiting))
	}
}

func TestAClaimedRegistrationIsNeverWithdrawn(t *testing.T) {
	b := newBench(t, NodeJob{ID: "901", State: "RUNNING", Minutes: 5})
	b.assigned(t, 2)
	taken := b.claim(t, "901", 2)
	b.assigned(t, 0)
	if !reflect.DeepEqual(names(filepath.Join(b.Claimed, "901")), taken) || len(b.runners.removed) != 0 {
		t.Fatalf("claimed %v, removed %v", names(filepath.Join(b.Claimed, "901")), b.runners.removed)
	}
}

func TestANodeThatIsGoneTakesItsRunnersWithIt(t *testing.T) {
	b := newBench(t, NodeJob{ID: "901", State: "RUNNING", Minutes: 5})
	b.assigned(t, 1)
	taken := b.claim(t, "901", 1)
	b.nodes.jobs = []NodeJob{{ID: "901", State: "COMPLETING"}}
	b.assigned(t, 1)
	if !reflect.DeepEqual(b.runners.removed, taken) {
		t.Fatalf("removed %v, want %v", b.runners.removed, taken)
	}
	if _, err := os.Stat(filepath.Join(b.Claimed, "901")); !os.IsNotExist(err) {
		t.Fatal("the folder of the node that is gone remains")
	}
	if len(names(b.Waiting)) != 1 || b.nodes.submitted != 1 {
		t.Fatalf("waiting %v, submitted %d", names(b.Waiting), b.nodes.submitted)
	}
}

func TestAHalfWrittenRegistrationIsRemoved(t *testing.T) {
	b := newBench(t, NodeJob{ID: "901", State: "PENDING"})
	os.MkdirAll(b.Waiting, 0o700)
	os.WriteFile(filepath.Join(b.Waiting, ".shepherd-campaign-dead"), nil, 0o600)
	b.assigned(t, 0)
	if !reflect.DeepEqual(b.runners.removed, []string{"shepherd-campaign-dead"}) || len(hidden(b.Waiting)) != 0 {
		t.Fatalf("removed %v, hidden %v", b.runners.removed, hidden(b.Waiting))
	}
}

func TestCampaignsOnANodeThatTakesNoNewOneDoNotUseUpTheNext(t *testing.T) {
	b := newBench(t, NodeJob{ID: "901", State: "RUNNING", Minutes: 5})
	capacity := 0
	b.Capacity = func(runners int) { capacity = runners }
	b.assigned(t, 2)
	taken := b.claim(t, "901", 2)
	b.runners.busy = map[string]bool{taken[0]: true, taken[1]: true}
	b.nodes.jobs[0].Minutes = 230
	b.assigned(t, 3)
	if len(names(b.Waiting)) != 1 || b.nodes.submitted != 1 || capacity != 4 {
		t.Fatalf("waiting %v, submitted %d, capacity %d", names(b.Waiting), b.nodes.submitted, capacity)
	}
	if !reflect.DeepEqual(names(filepath.Join(b.Claimed, "901")), taken) {
		t.Fatal("a busy runner's registration is gone")
	}
}

func TestAnIdleRunnerOnANodeThatTakesNoNewCampaignIsRemoved(t *testing.T) {
	b := newBench(t, NodeJob{ID: "901", State: "RUNNING", Minutes: 5})
	b.assigned(t, 2)
	taken := b.claim(t, "901", 2)
	b.runners.busy = map[string]bool{taken[0]: true}
	b.nodes.jobs[0].Minutes = 230
	b.assigned(t, 1)
	if !reflect.DeepEqual(names(filepath.Join(b.Claimed, "901")), taken[:1]) || !reflect.DeepEqual(b.runners.removed, taken[1:]) {
		t.Fatalf("claimed %v, removed %v", names(filepath.Join(b.Claimed, "901")), b.runners.removed)
	}
}

func TestARunnerThatEndedIsRemovedAndItsCardIsFree(t *testing.T) {
	b := newBench(t, NodeJob{ID: "901", State: "RUNNING", Minutes: 5})
	b.assigned(t, 1)
	taken := b.claim(t, "901", 1)
	folder := filepath.Join(b.Claimed, "901")
	os.Rename(filepath.Join(folder, taken[0]), filepath.Join(folder, "."+taken[0]))
	b.assigned(t, 1)
	if !reflect.DeepEqual(b.runners.removed, taken) || len(hidden(folder)) != 0 || len(names(b.Waiting)) != 1 {
		t.Fatalf("removed %v, hidden %v, waiting %v", b.runners.removed, hidden(folder), names(b.Waiting))
	}
	if b.nodes.submitted != 0 {
		t.Fatal("a second node was asked for though a card is free")
	}
}

func TestARunnerGitHubDoesNotRemoveKeepsItsFileForTheNextPoll(t *testing.T) {
	b := newBench(t, NodeJob{ID: "901", State: "RUNNING", Minutes: 5})
	b.assigned(t, 1)
	taken := b.claim(t, "901", 1)
	b.runners.busy = map[string]bool{taken[0]: true}
	b.nodes.jobs = nil
	b.assigned(t, 0)
	if !reflect.DeepEqual(names(filepath.Join(b.Claimed, "901")), taken) {
		t.Fatal("the registration of a runner that was not removed is gone")
	}
	b.runners.busy = nil
	b.assigned(t, 0)
	if _, err := os.Stat(filepath.Join(b.Claimed, "901")); !os.IsNotExist(err) || !reflect.DeepEqual(b.runners.removed, taken) {
		t.Fatalf("removed %v", b.runners.removed)
	}
}
