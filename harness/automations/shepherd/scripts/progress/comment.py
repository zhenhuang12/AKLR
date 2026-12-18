"""Keep one dashboard comment per issue or pull request.

Every call converges: it adopts the oldest comment that the dashboard author wrote with the marker,
deletes later duplicates a racing writer left, and edits the body only when it changed. A deleted
comment is created again on the next call. Comments of anyone else are never touched.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from github.api import GitHubApiError
from progress.dashboard import MARKER

PER_PAGE = 100


def list_comments(client, item):
    comments, page = [], 1
    while True:
        batch = client.request("GET", f"/issues/{int(item)}/comments?per_page={PER_PAGE}&page={page}")
        comments += batch
        if len(batch) < PER_PAGE:
            return comments
        page += 1


def is_dashboard(comment, author):
    return (comment.get("user") or {}).get("login") == author and (comment.get("body") or "").startswith(
        MARKER
    )


def publish(client, item, body, author, create):
    """Write `body` to the item's dashboard comment. Without one, create it only when `create`."""
    if not body.startswith(MARKER):
        raise ValueError("the dashboard body has no marker")
    ours = sorted((c for c in list_comments(client, item) if is_dashboard(c, author)), key=lambda c: c["id"])
    if not ours:
        if not create:
            return {"action": "skipped", "id": None, "updated_at": None}
        made = client.request("POST", f"/issues/{int(item)}/comments", {"body": body})
        return {"action": "created", "id": made["id"], "updated_at": made.get("updated_at")}
    kept, *duplicates = ours
    for duplicate in duplicates:
        try:
            client.request("DELETE", f"/issues/comments/{int(duplicate['id'])}", decode=False)
        except GitHubApiError as error:
            if error.code != 404:
                raise
    if kept.get("body") == body:
        return {"action": "unchanged", "id": kept["id"], "updated_at": kept.get("updated_at")}
    edited = client.request("PATCH", f"/issues/comments/{int(kept['id'])}", {"body": body})
    return {"action": "updated", "id": edited["id"], "updated_at": edited.get("updated_at")}
