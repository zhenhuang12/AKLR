"""Place a dispatch's targets on whole 8-GPU nodes, one GPU job per node."""

import itertools

NODE_GPUS = 8
# The most nodes one request holds at once, across all its dispatches. The runner scale set runs two.
MAX_NODES = 2
# The controller's unit timeout for a GPU job is four hours.
NODE_TIMEOUT_MINUTES = 240


def pack(ranks, max_nodes=MAX_NODES):
    """Give each target, by its zero-based index in the dispatch, disjoint devices of one node.

    Tries every assignment on the fewest nodes first, so a placement within `max_nodes` is found whenever
    one exists. Wider targets take the lower devices of their node, which aligns ranks of 1, 2, 4 and 8.
    """
    if not ranks:
        raise ValueError("a dispatch needs at least one target")
    for rank in ranks:
        if type(rank) is not int or not 1 <= rank <= NODE_GPUS:
            raise ValueError(f"a target runs on {rank!r} GPUs, not 1 to {NODE_GPUS} GPUs of one node")
    order = sorted(range(len(ranks)), key=lambda index: -ranks[index])
    fewest = -(-sum(ranks) // NODE_GPUS)
    for count in range(fewest, max_nodes + 1):
        for others in itertools.product(range(count), repeat=len(order) - 1):
            shards = [[] for _ in range(count)]
            used = [0] * count
            for index, shard in zip(order, (0, *others)):
                shards[shard].append(
                    {"index": index, "devices": list(range(used[shard], used[shard] + ranks[index]))}
                )
                used[shard] += ranks[index]
            if max(used) <= NODE_GPUS:
                return {
                    "include": [
                        {"shard": shard, "targets": sorted(targets, key=lambda target: target["index"])}
                        for shard, targets in enumerate(shards)
                    ]
                }
    raise ValueError(f"the targets of ranks {ranks} do not fit {max_nodes} node(s) of {NODE_GPUS} GPUs")
