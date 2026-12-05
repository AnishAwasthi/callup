/* In-memory DOM probe: checks game state/control wiring, not browser layout. */
import {test} from 'node:test';import assert from 'node:assert/strict';
import fs from 'node:fs';import vm from 'node:vm';import {webcrypto} from 'node:crypto';
const root=new URL('../',import.meta.url),read=name=>fs.readFileSync(new URL(name,root),'utf8');
function fixture(){
 const lineup=Array.from({length:9},(_,i)=>({id:i+2,name:`Test hitter ${i+1}`,side:'R',position:'DH'}));
 const d={lineup,pitchers:[{id:1,name:'Test pitcher',hand:'R'}],families:['Fastball'],outcomes:['miss','foul','foul_tip','single','double','triple','home_run','in_play_out','other_in_play'],contexts:{},locations:{'1|R|Fastball':[[0,.5,95,'FF','heart']]},matchups:{},usage:{'1|R':{n:100,types:[{code:'FF',n:100}]}},direct_matchups:{},model:{last_game:'2026-08-31',cutoff:'2026-09-01',pitches:1000},lineup_source:{url:'https://example.invalid',date:'2026-09-01'}};
 for(let b=0;b<4;b++)for(let s=0;s<3;s++)for(const previous of ['none','Fastball'])d.contexts[`1|R|${b}|${s}|${previous}`]={probabilities:{Fastball:1},count_sample:100,sequence_sample:30,previous:previous==='none'?null:previous};
 for(const h of lineup){for(const zone of ['heart','edge','outside'])d.matchups[`1|${h.id}|Fastball|${zone}`]={probabilities:[0,0,0,0,0,0,0,1,0]};d.direct_matchups[`1|${h.id}`]={pitches:10,swings:5,hitter_history_swings:50,pitcher_history_swings:60};}
 return d;
}
function game(){
 const elements=new Map();function el(id){if(!elements.has(id))elements.set(id,{value:id==='pitcher'?'1':id==='inningsSelect'?'1':'',innerHTML:'',textContent:'',hidden:false,dataset:{},classList:{add(){},remove(){}},setAttribute(){},getBoundingClientRect(){return{};},scrollIntoView(){},focus(){},click(){}});return elements.get(id);}
 let clock=0;const context=vm.createContext({console,crypto:webcrypto,document:{getElementById:el,body:{dataset:{}},activeElement:{tagName:'BODY'},addEventListener(){}},matchMedia:()=>({matches:true}),requestAnimationFrame:cb=>setImmediate(()=>cb(clock+=1000)),setTimeout:cb=>setImmediate(cb)});
 let script=read('team_game_prototype.html').match(/<script>([\s\S]*?)<\/script>/)[1];
 script=script.replace('__REVIEW_LOGIC__',read('hitter_review.js')).replace('__SIM_LOGIC__',read('hitter_simulation.js')).replace('__TEAM_DATA__',JSON.stringify(fixture())).replace('__TEAM_CONFIG__',JSON.stringify({seed:42,prototype:false}));
 vm.runInContext(script,context);return {context,el,run:code=>vm.runInContext(code,context)};
}
test('plan simulation completes innings and displays the repeated-run estimate',async()=>{
 const g=game();g.el('inningsSelect').value='3';g.run('resetGame()');
 await g.run('simulateLineup()');
 assert.equal(g.run('state.gameFinished'),true);assert.equal(g.run('state.records.length'),9);
 assert.equal(g.run('state.expectation.simulations'),200);assert.equal(g.run('state.expectation.mean'),0);
 assert.equal(g.run('state.inningOuts'),3);assert.equal(g.el('review').hidden,false);
 assert.match(g.el('expectedRuns').textContent,/200 repeats/);assert.match(g.el('reviewRows').innerHTML,/Test hitter 9/);
});
test('manual play uses the same inning completion and completed-PA review',async()=>{
 const g=game();g.run('startAtBat()');
 for(let i=0;i<3;i++){await g.run("play('swing')");if(i<2)g.run('nextHitter()');}
 assert.equal(g.run('state.gameFinished'),true);assert.equal(g.run('state.completed'),3);
 assert.equal(g.run('HitterReview.build(state.records,DATA.lineup).totals.pitchesPerPA'),1);
 g.run('startAtBat()');assert.equal(g.run('state.active'),false);
});
test('new game cancels a pending batch and clears old scores without deleting the plan',async()=>{
 const g=game();g.run("setTendency(2,'take')");const pending=g.run('simulateLineup()');g.run('resetGame()');await pending;
 assert.equal(g.run('state.records.length'),0);assert.equal(g.run('state.gameFinished'),false);
 assert.equal(g.run('tendencies[2]'),'take');
});
