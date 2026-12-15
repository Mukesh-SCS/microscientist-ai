// No browser or API key required. Exercises the actual demo adapter against shipped assets.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const root = path.resolve(__dirname, '..');
function loadTypescript() {
  const candidates = [
    process.env.MSA_TYPESCRIPT_MODULE,
    path.join(__dirname, 'node_modules/typescript'),
    path.join(root, 'studio/web/node_modules/typescript'),
  ].filter(Boolean);
  for (const cand of candidates) {
    try {
      const mod = require(cand);
      if (typeof mod.transpileModule === 'function') return mod;
    } catch {
      /* try next */
    }
  }
  throw new Error(
    'Need typescript with transpileModule (install typescript@5.x under scripts/ or set MSA_TYPESCRIPT_MODULE)',
  );
}
const ts = loadTypescript();
const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'msa-demo-'));
const source = path.join(root,'studio/web/src');
const publicDir = path.join(root,'studio/web/public');
function compile(rel){
  const file = path.join(source,rel+'.ts');
  const out = path.join(temp,rel+'.js');
  fs.mkdirSync(path.dirname(out),{recursive:true});
  const result = ts.transpileModule(fs.readFileSync(file,'utf8'), {compilerOptions:{module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2022}});
  fs.writeFileSync(out,result.outputText);
}
for(const rel of ['demo/artifacts','demo/dataProvider','demo/onnxInference','demo/router'])compile(rel);
fs.mkdirSync(path.join(temp,'lib'),{recursive:true});
fs.writeFileSync(path.join(temp,'lib/config.js'),'exports.assetUrl=p=>"/microscientist-ai/"+p; exports.APP_BASE="/microscientist-ai/";');
global.fetch=async (url)=>{
  const rel=String(url).replace(/^\/microscientist-ai\//,'');
  const p=path.resolve(publicDir,rel);
  assert.ok(p.startsWith(publicDir+path.sep),'Unexpected network or path: '+url);
  if(!fs.existsSync(p))return new Response('Not found',{status:404});
  return new Response(fs.readFileSync(p),{headers:{'Content-Type':p.endsWith('.json')?'application/json':'application/octet-stream'}});
};
const {handleDemoRequest:call,demoAssetForApiPath:asset}=require(path.join(temp,'demo/router.js'));
const json=async(p,init)=>{const x=await call(p,init);assert.ok(x.ok,`${p} returned ${x.status}`);return x.json()};
const post=body=>({method:'POST',body:JSON.stringify(body)});
(async()=>{
  const fields=await json('/api/fields'); assert.equal(fields.length,6);
  const geometry=await json('/api/preview/synthetic_demo/se/meta');assert.deepEqual(geometry.displayed_shape_yx,[256,256]);
  assert.equal(asset('/api/preview/synth_missing_bsd/gmag'),null);
  assert.ok(asset('/api/preview/synth_relief/qsum').endsWith('qsum.png'));
  const targets=await json('/api/planner/targets?field=synthetic_demo&policy=M2_reliability_fusion');assert.equal(targets.targets.length,5);
  const invalid=await json('/api/planner/targets?field=synthetic_demo&policy=B5_bsd_diffmag');assert.equal(invalid.status,'unavailable');assert.equal(invalid.targets.length,0);
  const csv=await call('/api/planner/export?field=synthetic_demo&policy=M2_reliability_fusion&fmt=csv');assert.match(csv.headers.get('content-type'),/text\/csv/);assert.equal((await csv.text()).split('\n').length,6);
  assert.equal((await call('/api/planner/export?field=synthetic_demo&policy=B5_bsd_diffmag&fmt=csv')).status,404);
  const audit=await json('/api/scientific/audit');assert.equal(audit.factorial_n100.length,10);assert.equal(audit.residual_independent.length,7);
  assert.deepEqual(await json('/api/results/random'),[]);
  assert.deepEqual(await json('/api/results/registration-sensitivity'),[]);
  const started=await json('/api/adaptive/start',post({field_id:'synth_relief'}));
  const tool=async name=>json('/api/adaptive/tool',post({session_id:started.session_id,tool:name}));
  assert.equal((await tool('summarize_investigation')).steps.length,0);
  assert.equal((await tool('reveal_recorded_observation')).status,'WITHHELD');
  const first=await tool('propose_next_measurement');assert.equal(first.proposal.cand_id,'synth_relief:c124_172');
  await tool('lock_measurement');assert.equal((await tool('reveal_recorded_observation')).budget_used,1);
  assert.equal((await tool('summarize_investigation')).steps.length,1);
  await json('/api/adaptive/start',post({field_id:'synth_missing_bsd'}));assert.equal((await call('/api/adaptive/tool',post({session_id:started.session_id,tool:'summarize_investigation'}))).status,409);
  console.log('Public demo adapter: passed (6 specimens, geometry, policy binding, missing BSD, CSV, aggregate data, reference ordering and stale sessions)');
})().catch(e=>{console.error(e);process.exitCode=1}).finally(()=>fs.rmSync(temp,{recursive:true,force:true}));
