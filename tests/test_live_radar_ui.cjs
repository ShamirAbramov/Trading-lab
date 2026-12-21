const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const html = fs.readFileSync(process.argv[2] || path.join(__dirname, "../tradinglab/ui/static/app.html"), "utf8");
const js = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const boot = js.indexOf('$("#nav").onclick');
assert.ok(boot > 0);
new vm.Script(js); // Parse the entire dashboard, including boot and scheduling.
const requested = [];
let dataset;
const sandbox = vm.createContext({
  URL, addEventListener() {}, fetch: async url => {
    requested.push(url);
    const result = url.startsWith("data/live_radar.json?") ? dataset : url.startsWith("data/market_daily.json?") ? {} : null;
    return {ok: result != null, json: async () => result};
  },
});
vm.runInContext(js.slice(0, boot), sandbox);
const run = script => vm.runInContext(script, sandbox);
const clock = ["2026-12-21T14:35:00Z", "2026-12-21T14:35:03.123456+00:00", "2026-12-21T14:35:04Z"];
const reasons = ["WIDE_SPREAD", "LOW_DOLLAR_VOLUME", "PRICE_BELOW_1_USD"];
const e = {
  status: "WATCH_ONLY", is_simulated_fill: false, eligibility: {liquidity_passed: true, is_simulated_fill: false},
  symbol: "EXAMPLE<svg>", company_name: "Test", headline: '<img src=x onerror="alert(1)">',
  event_time: clock[0], quote_time: clock[1], detection_time: clock[2],
  source_url: 'https://example.test/news?q=a&b=c', market: "US", metrics: {currency: "USD", last_price: 2},
};
const blocked = (reject_reason, source_url) => ({
  ...e, status: "WATCH_ONLY_BLOCKED", source_url, event_time: null, quote_time: "2026-02-30T10:21:00Z",
  eligibility: {liquidity_passed: false, is_simulated_fill: false, reject_reason},
});
const good = {
  schema_version: "1.0.0", trading_enabled: false,
  generated_at_utc: "2026-12-21T15:00:00Z", generated_at_ist: "2026-12-21T17:00:00+02:00",
  coverage_summary: {tase: {source_status: "unavailable", scanned_ok: 0}, us: {source_status: "partial", news_checked: 5}},
  active_watch: [e], blocked_watch: [blocked(reasons[0], "javascript:alert(1)"),
    blocked(reasons[1], "https://user:secret@example.test"), blocked(reasons[2], "//example.test")],
};
(async () => {
  dataset = good;
  await run("load()");
  assert.ok(requested.some(url => url.startsWith("data/live_radar.json?")));
  const section = run("liveRadarSection()");
  for (const name of ["renderToday", "renderBreakouts"]) assert.ok(run(name + "()").includes(section));
  assert.match(section, /מעקב בלבד/);
  assert.match(section, /unavailable/);
  assert.match(section, /partial/);
  assert.match(section, /מעקב חסום \(3\)/);
  assert.match(section, /<details [^>]+><summary>/);
  for (const [i, label] of ["Event Time", "Quote Time", "Detection Time"].entries()) {
    assert.ok(section.includes(label + '</bdi>: <bdi dir="ltr">' + clock[i] + '</bdi>'));
  }
  for (const reason of reasons) assert.ok(section.includes(reason));
  assert.match(section, /Event Time<\/bdi>: לא נרשם/);
  assert.match(section, /Quote Time<\/bdi>: לא נרשם/);
  assert.doesNotMatch(section, /2026-02-30|<svg>|<img|javascript:|user:secret|\bBUY\b|onclick/);
  assert.match(section, /&lt;img src=x onerror=&quot;alert\(1\)&quot;&gt;/);
  assert.match(section, /href="https:\/\/example.test\/news\?q=a&amp;b=c"/);
  assert.equal((section.match(/href=/g) || []).length, 1);
  const unsafe = [
    {...good, schema_version: 1},
    {...good, trading_enabled: 0},
    {...good, trading_enabled: true},
    {...good, active_watch: [{...e, is_simulated_fill: true}]},
    {...good, active_watch: [{...e, trading_enabled: true}]},
    {...good, active_watch: [{...e, is_simulated_fill: undefined}]},
    {...good, active_watch: [{...e, eligibility: {...e.eligibility, is_simulated_fill: true}}]},
    {...good, active_watch: [blocked(reasons[0])]},
    {...good, blocked_watch: [e]},
  ];
  for (const x of unsafe) {
    dataset = x;
    await run("load()");
    const result = run("liveRadarSection()");
    assert.match(result, /מצב בטיחות לא תקינים/);
    assert.doesNotMatch(result, /EXAMPLE/);
  }
  dataset = null;
  await run("load()");
  assert.match(run("liveRadarSection()"), /לא זמינים/);
  dataset = {...good, active_watch: [], blocked_watch: []};
  await run("load()");
  assert.match(run("liveRadarSection()"), /אין פריטים פעילים בתוצר שקיבלנו/);
  console.log("live radar UI renderer tests passed: both dashboard tabs, clocks, feed states, and fail-closed input");
})().catch(e => { console.error(e); process.exitCode = 1; });
