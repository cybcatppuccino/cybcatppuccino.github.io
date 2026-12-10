/* Pure explicit-expression presentation: no invariant or coefficient computation. */
(function(){'use strict';
function expression(gp){if(typeof gp!=='string')throw Error('Missing explicit polynomial');return {gp:gp.replace(/\bgamma\b/g,'Gamma'),displayGp:gp,tex:gp.length>2400?null:gp.replace(/\b(alpha|beta|gamma|delta)\b/g,'\\$1').replace(/\^(\d+)/g,'^{$1}').replace(/\*/g,'\\,')}}
function calculate(record,order){return order.map(i=>{const s=record.surfaces[i-1];return {A:expression(s.A_gp),B:expression(s.B_gp)}})}
window.V39Exact={expression,calculate};
})();
