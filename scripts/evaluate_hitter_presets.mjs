/* Reproducible behavioral check, not held-out calibration or causal evaluation.
   node scripts/evaluate_hitter_presets.mjs [prepared-model.json] [repeats=25]
*/
import fs from 'node:fs';
import {createRequire} from 'node:module';
const require=createRequire(import.meta.url),S=require('../hitter_simulation.js'),R=require('../hitter_review.js');
const path=process.argv[2]||'data/processed/team-simulator.json',repeats=Number(process.argv[3]||25);
if(!Number.isInteger(repeats)||repeats<2)throw new Error('Use at least two repeats.');
const data=JSON.parse(fs.readFileSync(path,'utf8')),rows=[];
for(const pitcher of data.pitchers.filter(p=>p.role!=='bullpen'))for(const preset of S.presets){
 const runs=[],totals={pa:0,pitches:0,hits:0,walks:0,strikeouts:0,swings:0,misses:0,chases:0,outsidePitches:0};
 for(let seed=1;seed<=repeats;seed++){
  const tendencies=Object.fromEntries(data.lineup.map(h=>[h.id,{defaultPreset:preset.id,byPA:{}}]));
  const g=S.simulate(data,{pitcherId:pitcher.id,tendencies,innings:9,seed,bullpenPolicy:'balanced'}),r=R.build(g.records,data.lineup).totals;
  if(!g.gameFinished||g.inningOuts!==3||r.runs!==g.runs||g.runsByInning.reduce((a,b)=>a+b,0)!==g.runs)throw new Error('Scoring ledger mismatch');
  // Every completed PA leaves one batter out, scored or stranded.
  if(r.pa!==27+g.runs+g.leftOnBase)throw new Error('Baserunner conservation failure');
  for(const [i,h] of data.lineup.entries()){
   const records=g.records.filter(r=>r.hitterId===h.id);
   if(records.some((r,j)=>r.appearance!==j+1))throw new Error('Appearance counter mismatch for hitter '+i);
  }
  runs.push(g.runs);for(const key of Object.keys(totals))totals[key]+=r[key];
 }
 rows.push({pitcher:pitcher.name,preset:preset.id,repeats,expected_runs:S.expectation(runs),pitches_per_pa:totals.pitches/totals.pa,walks_per_pa:totals.walks/totals.pa,hits_per_pa:totals.hits/totals.pa,chase_rate:totals.outsidePitches?totals.chases/totals.outsidePitches:null});
}
console.log(JSON.stringify({cutoff:data.model.cutoff,simulation_count:rows.length*repeats,scope:'Behavioral check only; model not calibrated and preset effects assumed',rows},null,2));
