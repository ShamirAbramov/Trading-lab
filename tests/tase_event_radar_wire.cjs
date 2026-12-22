const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");
const py = process.env.PYTHON || "python";
const code = `
import json
from datetime import datetime
from tradinglab.tase_event_radar import load_universe, scan_maya_payload
_, issuers=load_universe()
fields=dict(report_id="id",title="title",published_at="t",category="kind",source_url="url",security_id="id_stock")
fixtures={"rows":[{"id":"101","title":"New contract","t":"2026-12-21T09:52:00+02:00",
                    "kind":"contract","url":"https://maya.tase.co.il/reports/details/101","id_stock":"1091065"}]}
result=scan_maya_payload(lambda:fixtures,detection_time=datetime.fromisoformat("2026-12-21T10:05:00+02:00"),
                         issuers=issuers,field_map=fields,envelope="rows")
print(json.dumps(result))
`;
const events = JSON.parse(execFileSync(py, ["-c", code], { encoding: "utf8" }));
assert.equal(events.length, 1);
const watch = events[0];
assert.equal(watch.status, "WATCH_ONLY");
assert.equal(watch.is_simulated_fill, false);
assert.equal(watch.event_time_ist, "2026-12-21T09:52:00+02:00");
assert.equal(watch.detection_time_ist, "2026-12-21T10:05:00+02:00");
assert.ok(Date.parse(watch.event_time) < Date.parse(watch.detection_time));
for (const key of ["order", "side", "shares", "entry_price", "fill_price"]) assert.ok(!(key in watch));
console.log("Python output satisfies Node watch-only timestamp contract.");
