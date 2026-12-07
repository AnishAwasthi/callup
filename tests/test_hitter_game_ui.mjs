/* Actual HTML/events; jsdom does not verify browser layout. */
import {test} from 'node:test';import assert from 'node:assert/strict';
import fs from 'node:fs';import {JSDOM,VirtualConsole} from 'jsdom';
const root=new URL('../',import.meta.url),read=name=>fs.readFileSync(new URL(name,root),'utf8');
function fixture(){
 const lineup=Array.from({length:9},(_,i)=>({id:i+2,name:`Test hitter ${i+1}`,side:'R',position:'DH'}));
 const d={lineup,pitchers:[{id:1,name:'Test pitcher',hand:'R'}],families:['Fastball'],outcomes:['miss','foul','foul_tip','single','double','triple','home_run','in_play_out','other_in_play'],contexts:{},locations:{'1|R|Fastball':[[0,.5,95,'FF','heart']]},matchups:{},usage:{'1|R':{n:100,types:[{code:'FF',n:100}]}},direct_matchups:{},model:{last_game:'2026-08-31',cutoff:'2026-09-01',pitches:1000},lineup_source:{url:'https://example.invalid',date:'2026-09-01'}};
 for(let b=0;b<4;b++)for(let s=0;s<3;s++)for(const previous of ['none','Fastball'])d.contexts[`1|R|${b}|${s}|${previous}`]={probabilities:{Fastball:1},count_sample:100,sequence_sample:30,previous:previous==='none'?null:previous};
 for(const h of lineup){for(const zone of ['heart','edge','outside'])d.matchups[`1|${h.id}|Fastball|${zone}`]={probabilities:[0,0,0,0,0,0,0,1,0]};d.direct_matchups[`1|${h.id}`]={pitches:10,swings:5,hitter_history_swings:50,pitcher_history_swings:60};}
 d.swing_behavior={profiles:{},summaries:{}};
 for(const h of lineup){for(let b=0;b<4;b++)for(let s=0;s<3;s++)for(const z of ['heart','edge','outside'])d.swing_behavior.profiles[`${h.id}|R|${b}|${s}|Fastball|${z}`]={probability:1,pitches:20};d.swing_behavior.summaries[`${h.id}|R`]={all:{pitches:100,swings:100},first_pitch:{pitches:20,swings:20},in_zone:{pitches:100,swings:100},outside:{pitches:0,swings:0}};}
 return d;
}

function game(mode,config={}){let html=read(mode==='pitch'?'pitch_game.html':'auto_sim.html');
for(const [k,v] of Object.entries({__SIM_LOGIC__:read('hitter_simulation.js'),__REVIEW_LOGIC__:read('hitter_review.js'),__TEAM_DATA__:JSON.stringify(fixture()),__TEAM_CONFIG__:JSON.stringify({seed:42,prototype:false,...config})}))html=html.replace(k,()=>v);
const errors=[],vc=new VirtualConsole();vc.on('jsdomError',e=>errors.push(e));
const dom=new JSDOM(html,{runScripts:'dangerously',pretendToBeVisual:true,virtualConsole:vc,beforeParse(w){w.matchMedia=()=>({matches:true});w.HTMLElement.prototype.scrollIntoView=function(){};}});
return {w:dom.window,el:id=>dom.window.document.getElementById(id),errors};}
async function waitFor(fn){const end=Date.now()+10000;while(!fn()){if(Date.now()>end)throw new Error('UI timeout');await new Promise(r=>setTimeout(r,10));}}
test('manual buttons start, take, swing and advance hitters',async()=>{const g=game('pitch');try{
assert.equal(g.el('minStrike'),null);assert.equal(g.el('runButton'),null);
assert.equal(g.w.document.querySelectorAll('#actions button:enabled').length,0);
g.el('startButton').click();assert.equal(g.w.document.querySelectorAll('#actions button:enabled').length,5);
g.w.document.querySelector('#actions button').click();await waitFor(()=>g.el('pitchLog').children.length===1);assert.match(g.el('count').textContent,/0–1/);
g.w.document.querySelectorAll('#actions button')[1].click();await waitFor(()=>g.el('count').textContent==='END');
g.el('startButton').click();assert.match(g.el('batterName').textContent,/Test hitter 2/);assert.deepEqual(g.errors,[]);
}finally{g.w.close();}});
test('auto controls edit count-specific plans and complete nine innings with comparison',async()=>{const g=game('auto');try{
assert.equal(g.el('actions'),null);assert.equal(g.el('startButton'),null);
g.el('useAdvanced').click();g.el('takeFirst').click();assert.equal(g.el('decision').textContent,'Take this pitch');
g.el('editCount').value='0-2';g.el('editCount').dispatchEvent(new g.w.Event('change'));
g.el('protect').click();g.el('minStrike').value='100';g.el('minStrike').dispatchEvent(new g.w.Event('input'));
assert.match(g.el('overrideNote').textContent,/explicit 0-2/);
g.el('runButton').click();assert.equal(g.el('runButton').disabled,true);await waitFor(()=>g.el('status').textContent.startsWith('Complete.'));
assert.match(g.el('resultSettings').textContent,/9 offensive innings/);assert.match(g.el('stats').textContent,/27Completed PA/);
assert.equal(g.el('resultRows').children.length,9);assert.match(g.el('expected').textContent,/200 repeats/);assert.match(g.el('comparison').textContent,/Normal-approach baseline/);assert.deepEqual(g.errors,[]);
}finally{g.w.close();}});
test('cancel unlocks controls and a subsequent run works',async()=>{const g=game('auto');try{
g.el('runButton').click();g.el('cancelButton').click();await new Promise(r=>setTimeout(r,30));assert.equal(g.el('runButton').disabled,false);assert.match(g.el('status').textContent,/cancelled/i);
g.el('runButton').click();await waitFor(()=>g.el('status').textContent.startsWith('Complete.'));assert.deepEqual(g.errors,[]);
}finally{g.w.close();}});

test('preset schedule stays specific to each hitter and records per-PA approaches',async()=>{const g=game('auto');try{
const change=(id,value)=>{g.el(id).value=value;g.el(id).dispatchEvent(new g.w.Event('change'));};
assert.equal(g.el('advanced').open,false);assert.equal(g.el('defaultPreset').options.length,8);
change('pa1','take_first');change('pa2','fastballs');assert.equal(g.el('decision').textContent,'Take this pitch');
change('previewPA','2');assert.match(g.el('previewPreset').textContent,/Hunt fastballs/);
change('editHitter','3');assert.equal(g.el('pa1').value,'');change('editHitter','2');assert.equal(g.el('pa1').value,'take_first');
g.el('runButton').click();await waitFor(()=>g.el('status').textContent.startsWith('Complete.'));
const rows=[...g.el('paRows').rows].filter(r=>r.cells[1].textContent==='Test hitter 1');
assert.match(rows[0].textContent,/Take first pitch/);assert.match(rows[1].textContent,/Hunt fastballs/);assert.match(rows[2].textContent,/Normal approach/);
assert.match(g.el('approachRows').textContent,/Take first pitch/);assert.match(g.el('repeatMetrics').textContent,/pitches\/PA/);
change('pa4plus','breaking');change('previewPA','4');assert.match(g.el('previewPreset').textContent,/Sit breaking ball/);
g.el('copyAll').click();change('editHitter','3');assert.equal(g.el('pa2').value,'fastballs');
g.el('resetHitter').click();assert.equal(g.el('pa2').value,'');change('editHitter','2');assert.equal(g.el('pa2').value,'fastballs');assert.deepEqual(g.errors,[]);
}finally{g.w.close();}});

test('analyzed candidate is optional, loads explicitly and preserves editable hitter controls',()=>{
 const plan=Object.fromEntries(fixture().lineup.map(h=>[h.id,{defaultPreset:'work_count',byPA:{1:'first_fastball'},advanced:null}]));
 const g=game('auto',{managerCandidate:{plan,mean:3.5,delta:.5}});try{
 assert.equal(g.el('candidatePanel').hidden,false);assert.match(g.el('candidateEvidence').textContent,/Independent-seed/);
 g.el('loadCandidateButton').click();assert.equal(g.el('defaultPreset').value,'work_count');assert.equal(g.el('pa1').value,'first_fastball');assert.equal(g.el('bullpenPolicy').value,'balanced');assert.equal(g.el('defaultPreset').disabled,false);assert.deepEqual(g.errors,[]);
 }finally{g.w.close();}
});
