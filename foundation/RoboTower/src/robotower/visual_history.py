"""Bound image uploads to current sensors plus explicitly recalled same-run frames.

Raw observations and native histories stay immutable. Only serialized image blocks
are projected; all non-image values, including opaque reasoning, pass unchanged.
"""
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import threading

VERSION = "latest-and-recall-v1"
INSTRUCTIONS = """Visual history protocol: latest-and-recall-v1.
Every inference includes the latest complete sensor views. Earlier images remain
in a same-episode local archive; historical text, actions and feedback are retained.
To inspect an earlier image, use robot_control.robot with request
{op:"observe", history_step:20, camera:"cam_left_wrist"} (choose an actually observed
step and camera label). This is a read-only archive lookup, not a new observation:
it does not advance physics or consume a robot request. Render returned images.
An archived image is supplied for the next completed inference only; request it
again when needed. Do not interpret an old image as the current scene. These rules
supersede the earlier tool description's every-request-counts statement for archive
lookups only. All physical robot calls still count toward the unchanged budget.
"""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def image_nodes(value):
    if isinstance(value, dict):
        if value.get("type") == "input_image":
            yield value
        else:
            for child in value.values():
                yield from image_nodes(child)
    elif isinstance(value, list):
        for child in value:
            yield from image_nodes(child)


class VisualHistory:
    def __init__(self, output, validate_mcp):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.validate = validate_mcp
        self.frames = {}
        self.by_uri = {}
        self.latest = -1
        self.pending = {}
        self.serial = 0
        self.lock = threading.RLock()
        self.fixed = set()
        state_path = self.output / "pending.json"
        if state_path.exists():
            saved = json.loads(state_path.read_text())
            self.serial = saved["serial"]
            self.pending = {int(k):tuple(v) for k,v in saved["pending"].items()}

    def save_pending(self):
        temp = self.output / "pending.tmp"
        temp.write_text(json.dumps({"serial":self.serial, "pending":self.pending}) + "\n")
        temp.replace(self.output / "pending.json")

    def register(self, raw, source):
        self.validate(raw)
        packet = json.loads(raw["content"][0]["text"])
        step = packet["state"]["interactions"]
        source = Path(source).resolve()
        rows = {}
        label = None
        for block in raw["content"][1:]:
            if block["type"] == "text":
                label = block["text"]
            else:
                if label is None or label in rows or block["mimeType"] != "image/png":
                    raise ValueError("Invalid archived camera label or format")
                payload = base64.b64decode(block["data"], validate=True)
                if not payload.startswith(b"\x89PNG\r\n\x1a\n"):
                    raise ValueError("Archived sensor is not a PNG")
                uri = "data:image/png;base64," + block["data"]
                rows[label] = {"uri": uri, "sha256": sha(payload), "source": str(source)}
                label = None
        if not rows:
            raise ValueError("No complete archived sensor views")
        with self.lock:
            old = self.frames.get(step)
            if old and {k:v["sha256"] for k,v in old.items()} != {k:v["sha256"] for k,v in rows.items()}:
                raise ValueError("Conflicting observations at the same interaction")
            self.frames[step] = rows
            self.latest = max(self.latest, step)
            for camera, row in rows.items():
                self.by_uri.setdefault(row["uri"], (step, camera))
            self.save_index()

    def save_index(self):
        index = {"protocol": VERSION, "latest_step": self.latest,
                 "frames": {str(s): {c:{k:v for k,v in r.items() if k != "uri"}
                                      for c,r in rows.items()} for s,rows in self.frames.items()}}
        temp = self.output / "index.tmp"
        temp.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n")
        temp.replace(self.output / "index.json")

    def recall(self, request):
        if set(request) != {"op", "history_step", "camera"} or request["op"] != "observe":
            raise ValueError("Use only op=observe, history_step and camera for archive lookup")
        step, camera = request["history_step"], request["camera"]
        if type(step) is not int or not isinstance(camera, str):
            raise ValueError("Archive lookup requires an integer step and camera label")
        with self.lock:
            if step not in self.frames or camera not in self.frames[step]:
                raise ValueError("No such same-episode observed frame")
            row = self.frames[step][camera]
            # Revalidate the immutable receipt before serving a cached frame.
            raw = json.loads(Path(row["source"]).read_text())
            self.validate(raw)
            if json.loads(raw["content"][0]["text"])["state"]["interactions"] != step:
                raise ValueError("Archived receipt changed interaction")
            blocks = raw["content"]
            match = [blocks[i+1] for i,b in enumerate(blocks[:-1])
                     if b.get("type") == "text" and b.get("text") == camera]
            if len(match) != 1 or match[0].get("type") != "image":
                raise ValueError("Archived receipt camera changed")
            if sha(base64.b64decode(match[0]["data"], validate=True)) != row["sha256"]:
                raise ValueError("Archived image hash changed")
            self.serial += 1
            self.pending[self.serial] = (step, camera)
            self.save_pending()
            receipt = {"history_step":step, "camera":camera, "sha256":row["sha256"],
                       "read_only":True, "current_step":self.latest, "recall_id":self.serial}
            with (self.output / "recalls.jsonl").open("a") as stream:
                stream.write(json.dumps(receipt) + "\n")
            return {"content":[{"type":"text", "text":json.dumps(receipt)}, match[0]]}

    def project(self, body):
        if body.get("previous_response_id") or body.get("conversation"):
            raise ValueError("Visual projection requires explicit HTTP history")
        with self.lock:
            current_counts = Counter(r["uri"] for r in self.frames.get(self.latest, {}).values())
            current = set(current_counts)
            ticket = dict(self.pending)
            recalled = {self.frames[s][c]["uri"] for s,c in ticket.values()}
            wanted = current | recalled | self.fixed
            nodes = list(image_nodes(body.get("input", [])))
            for node in nodes:
                if node.get("image_url") not in self.by_uri and node.get("image_url") not in self.fixed:
                    raise ValueError("Image has no declared observation provenance")
            counts = Counter(n["image_url"] for n in nodes)
            present = set(counts)
            required = Counter({uri:max(current_counts[uri], 1) for uri in current | recalled})
            if any(counts[uri] < count for uri,count in required.items()):
                raise ValueError("Latest or requested historical images were not rendered")
            # Keep the final occurrence so repeated handoffs cannot grow the payload.
            remaining = Counter(n["image_url"] for n in nodes)
            keep_counts = Counter({uri:max(current_counts[uri], 1) for uri in wanted})
            for uri in self.fixed:
                keep_counts[uri] = remaining[uri]
            def visit(value):
                if isinstance(value, dict):
                    if value.get("type") == "input_image":
                        uri = value["image_url"]
                        remaining[uri] -= 1
                        if remaining[uri] < keep_counts[uri]:
                            return dict(value)
                        step, camera = self.by_uri.get(uri, ("fixed", "demonstration"))
                        return {"type":"input_text", "text":f"[Archived image: step={step}, camera={camera}; available by archive lookup.]"}
                    return {k:visit(v) for k,v in value.items()}
                if isinstance(value, list):
                    return [visit(v) for v in value]
                return value
            projected = {**body, "input":visit(body.get("input", []))}
            report = {"protocol":VERSION, "latest_step":self.latest,
                      "images_before":len(nodes), "images_after":len(list(image_nodes(projected["input"]))),
                      "recall_ids":list(ticket), "selected_sha256":[sha(u.encode()) for u in sorted(wanted & present)]}
            return projected, report, ticket

    def completed(self, ticket):
        with self.lock:
            for number, uri in ticket.items():
                if self.pending.get(number) == uri:
                    del self.pending[number]
            self.save_pending()
