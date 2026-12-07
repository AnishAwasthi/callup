import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
const {build}=createRequire(import.meta.url)('../hitter_review.js');
const pitch=(changes={})=>({swung:true,result:'miss',family:'Fastball',zone:'heart',action:'Fastball',...changes});
test('walks count as plate appearances and P/PA is weighted by completed PA',()=>{
  const review=build([
    {hitterId:1,name:'A',terminal:'hit',pitches:[pitch({result:'single'}),pitch({swung:false,result:'ball'})]},
    {hitterId:1,name:'A',terminal:'walk',pitches:Array.from({length:4},()=>pitch({swung:false,result:'ball'}))},
    {hitterId:2,name:'B',terminal:'strikeout',pitches:Array.from({length:3},()=>pitch())}
  ]);
  assert.equal(review.totals.pa,3);assert.equal(review.totals.pitches,9);
  assert.equal(review.totals.pitchesPerPA,3);
  assert.equal(review.totals.hits,1);assert.equal(review.totals.walks,1);assert.equal(review.totals.strikeouts,1);
  assert.equal(review.hitters[0].pitchesPerPA,3);
});
test('target-family and in-zone misses have separate, explicit denominators',()=>{
  const row=build([{hitterId:1,name:'A',terminal:'hit',pitches:[
    pitch(),pitch({family:'Breaking ball'}),pitch({result:'foul_tip'}),
    pitch({result:'single',action:'swing'}),pitch({swung:false,result:'called_strike'}),
    pitch({zone:'outside'})
  ]}]).totals;
  assert.equal(row.swings,5);assert.equal(row.misses,3);assert.equal(row.fouls,1);
  assert.equal(row.zoneSwings,4);assert.equal(row.zoneMisses,2);
  assert.equal(row.targetSwings,3);assert.equal(row.targetMisses,2);
  assert.equal(row.targetWhiffRate,2/3);
});
test('empty and untargeted groups report unavailable rates rather than zero success',()=>{
  const r=build([],[{id:1,name:'A'}]);
  assert.equal(r.totals.pitchesPerPA,null);assert.equal(r.hitters[0].whiffRate,null);
  const r2=build([{hitterId:1,name:'A',terminal:'hit',pitches:[pitch({action:'swing',result:'single'})]}]);
  assert.equal(r2.totals.targetWhiffRate,null);assert.equal(r2.totals.whiffRate,0);
});
test('runs are credited to the scoring runner, not automatically the batter',()=>{
 const r=build([{hitterId:1,name:'A',terminal:'walk',pitches:[]},
  {hitterId:2,name:'B',terminal:'hit',pitches:[],scoredIds:[1]}]);
 assert.equal(r.totals.runs,1);assert.equal(r.hitters[0].runs,1);assert.equal(r.hitters[1].runs,0);
});
test('chase and called-strike metrics preserve their observed denominators',()=>{
 const t=build([{hitterId:1,name:'A',terminal:'strikeout',pitches:[
 pitch({zone:'outside'}),pitch({zone:'outside',swung:false,result:'ball'}),
 pitch({swung:false,result:'called_strike'}),pitch({result:'foul'})]}]).totals;
 assert.equal(t.outsidePitches,2);assert.equal(t.chases,1);assert.equal(t.calledStrikes,1);
});
