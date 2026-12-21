/* Node + DOM stubs: run the real app renderers from app.html or the generated cloud site.
 * No network, live settings, or browser packages. Usage: node tests/test_event_timing_ui.cjs [site/index.html]
 */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const html = fs.readFileSync(process.argv[2] || path.join(__dirname, '../tradinglab/ui/static/app.html'), 'utf8');
const source = [...html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g)]
  .map(m => m[1]).find(s => s.includes('function openStock'));
assert.ok(source, 'app script available');
new vm.Script(source); // parse every line, including the normal boot code
const startup = source.indexOf('$("#nav").onclick');
assert.ok(startup > 0);
const sheet = {dataset:{}, classList:{add(){}}, innerHTML:''};
const DOM = {querySelector: selector => selector === '#sheet' ? sheet : null,
             body:{classList:{add(){}}}};
const ctx = vm.createContext({document:DOM, addEventListener(){}, setTimeout(){}, Intl, console});
vm.runInContext(source.slice(0,startup),ctx);
const saved = '2026-12-21T15:04:01.123456Z', detected = '2026-12-21T15:04:18Z';
const priceTime = '2026-12-21T15:04:22Z';
ctx.fixture = {saved,detected,priceTime};
const info = vm.runInContext(`
  market=()=>({open:true,label:'fixture',hours:''});
  drawPro=()=>{};
  const event={symbol:'AAA',quote_at:fixture.saved,observed_at:fixture.detected,
    signal_time:'2026-12-21T15:04:00Z', time:'2026-12-21T15:04:00Z',
    price:100,stop:98,target:104,ref_price:100,mode:'day',grade:'A',strategy:'orb',proven:true,suggested_qty:1};
  D.fx=3.3; const now=new Date().toISOString();
  D.market_daily={updated:'2026-12-20T00:00:00Z',bars:{AAA:[['2026-12-18',99,102,97,100,1000]]}};
  D.scan_day={market_as_of:now,opportunities:[event]};
  D.market_live={updated:now,prices:{AAA:{price:101,quote_at:fixture.priceTime}}};
  D.opening={days:{'2026-12-21':{watch:[{...event,last:100}],trades:{}}}};
  openStock('AAA','day',false);
  const first=$('#sheet').innerHTML;
  const cards=sigCard(event,{noBtn:true})+openingCard()+sigRow(event);
  delete event.quote_at; delete event.observed_at; D.market_live.prices.AAA=101;
  openStock('AAA','day',false);
  const legacy=$('#sheet').innerHTML;
  ({first,cards,legacy,impossible:eventTimeValue("2026-02-30T15:04:18Z")});
`,ctx);
const times = s => [...s.matchAll(/datetime="([^"]+)"/g)].map(m=>m[1]);
assert.deepEqual(times(info.first),[priceTime,saved,detected]);
assert.match(info.first,/Quote Time/);
assert.match(info.first,/Detection Time/);
assert.match(info.first,/Simulated/);
assert.match(info.first,/עדכון תצוגה/);
assert.match(info.cards,/מעקב בלבד/);
assert.match(info.cards,/Simulated/);
assert.deepEqual(times(info.cards),[saved,detected,saved,detected,saved,detected]);
assert.deepEqual(times(info.legacy),[]);
assert.equal(info.legacy.split('לא נרשם').length-1,3);
assert.equal(info.impossible,'<span>לא נרשם</span>');
console.log('dashboard fixture: symbol/radar/opening/scan renderers distinguish exact and missing times');
