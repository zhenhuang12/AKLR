"""What the owner sees on the issue: the progress comment, the agents' comments and the status label."""

import hashlib
import subprocess
import sys

import dispatch
import request


class Report:
    # The progress comment.

    def report(self, record):
        frozen, status = record["frozen"], record["status"]
        lines = [
            f"**shepherd: {status}.** Frozen from this issue as `{frozen['by']}` labeled it at {frozen['at']} "
            f"(text `{frozen['sha256'][:12]}`). Later edits and comments have no effect until a member labels "
            "the issue `shepherd` again; closing the issue stops the request.",
        ]
        if record.get("alert") and status in request.STOPPED:
            lines += [
                "",
                f"> [!WARNING]\n> {record['alert'].splitlines()[0]}",
                "",
                *record["alert"].splitlines()[1:],
            ]
        if record["message"]:
            lines += ["", record["message"].replace("@", "@\u200b")]
        if record.get("refused"):
            lines += ["", "Refused by the limits: " + "; ".join(record["refused"]) + "."]
        lines += [line for call in self.hooked(self.owners(record), "report_lines") for line in call(record)]
        text = frozen["text"].replace("@", "@\u200b").replace("~~~~", "~~~")
        lines += [
            "",
            "<details><summary>The request as frozen</summary>",
            "",
            "~~~~text",
            text,
            "~~~~",
            "",
            "</details>",
        ]
        return "\n".join(lines)

    def progress(self):
        for record in self.records():
            held = record.get("pass") or {}
            if held.get("run") == self.run:
                del record["pass"]
                self.save(record, bump=False)
        return self.publish()

    def publish(self):
        try:
            return self.published()
        except subprocess.CalledProcessError as error:
            print(f"the progress comment was not written: {(error.stderr or '')[:300]}", file=sys.stderr)
            return {}

    def published(self):
        gh = dispatch.gh
        published = {}
        for record in self.records():
            while record.get("say"):
                said = record["say"][0].replace("@", "@\u200b")
                gh("api", f"repos/{self.repository}/issues/{record['issue']}/comments", "-f", f"body={said}")
                record["say"].pop(0)
                self.save(record, bump=False)
            body = self.report(record)
            digest = hashlib.sha256((body + record["status"]).encode()).hexdigest()
            if record.get("published") == digest:
                continue
            issue = record["issue"]
            if record.get("comment"):
                gh(
                    "api",
                    "-X",
                    "PATCH",
                    f"repos/{self.repository}/issues/comments/{record['comment']}",
                    "-f",
                    f"body={body}",
                )
            else:
                created = gh(
                    "api",
                    f"repos/{self.repository}/issues/{issue}/comments",
                    "-f",
                    f"body={body}",
                    "--jq",
                    ".id",
                )
                record["comment"] = int(created)
                self.save(record, bump=False)
            label, others = (
                f"shepherd:{record['status']}",
                [f"shepherd:{s}" for s in request.STATUSES if s != record["status"]],
            )
            edit = (
                "issue",
                "edit",
                str(issue),
                "--repo",
                self.repository,
                "--add-label",
                label,
                "--remove-label",
                ",".join(others),
            )
            try:
                gh(*edit)
            except subprocess.CalledProcessError:
                for status in request.STATUSES:
                    gh(
                        "label",
                        "create",
                        f"shepherd:{status}",
                        "--repo",
                        self.repository,
                        "--force",
                        "--color",
                        "5319e7",
                    )
                gh(*edit)
            record["published"] = digest
            self.save(record, bump=False)
            published[issue] = record["status"]
        return published
