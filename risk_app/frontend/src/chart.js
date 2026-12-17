export function paint(ref,m,decile){
 const g=ref.current,w=g.clientWidth,h=g.clientHeight;if(!w||!h)return;
 const d=window.devicePixelRatio||1;g.width=Math.round(w*d);g.height=Math.round(h*d);
 const c=g.getContext('2d');c.scale(d,d);const l=39,r=w-16,t=17,b=h-42,step=(r-l)/9,x=i=>l+i*step,y=v=>b-(b-t)*v/30;
 const line=(a,b,k,j,color)=>{c.strokeStyle=color;c.beginPath();c.moveTo(a,b);c.lineTo(k,j);c.stroke()};
 c.font='12px -apple-system, Arial, sans-serif';c.textAlign='right';c.fillStyle='#536a7a';
 for(let n=0;n<=30;n+=5){line(l,y(n),r,y(n),'#e0e8ef');c.fillText(n+'%',l-8,y(n)+4)}
 c.textAlign='center';m.rows.forEach((_,i)=>c.fillText(i+1,x(i),b+18));c.fillText('Risk decile',(l+r)/2,h-3);
 line(x(decile),t,x(decile),b,'#9aafbf');
 ['#125fbb','#03856e','#c16a1b'].forEach((color,j)=>{
 c.beginPath();m.rows.forEach((v,i)=>i?c.lineTo(x(i),y(v[j+1])):c.moveTo(x(i),y(v[j+1])));
 if(!j){c.save();c.lineTo(r,b);c.lineTo(l,b);c.closePath();let gradient=c.createLinearGradient(0,t,0,b);gradient.addColorStop(0,'#125fbb23');gradient.addColorStop(1,'#125fbb03');c.fillStyle=gradient;c.fill();c.restore();c.beginPath();m.rows.forEach((v,i)=>i?c.lineTo(x(i),y(v[1])):c.moveTo(x(i),y(v[1])))}
 c.strokeStyle=color;c.lineWidth=j?2.3:3;c.lineCap='round';c.setLineDash([[],[6,5],[1,5]][j]);c.stroke();c.setLineDash([]);
 m.rows.forEach((v,i)=>{if(j&&i!==decile)return;c.beginPath();c.arc(x(i),y(v[j+1]),i===decile?4.4:3.1,0,2*Math.PI);c.fillStyle=color;c.fill();c.lineWidth=1.4;c.strokeStyle='white';c.stroke()})
 });

}

export function paintStrategy(ref,strategy,models,selected,rate){
 const g=ref.current,w=g.clientWidth,h=g.clientHeight;if(!w||!h)return;
 const d=window.devicePixelRatio||1;g.width=Math.round(w*d);g.height=Math.round(h*d);
 const c=g.getContext('2d');c.scale(d,d);
 const values=Object.values(strategy).flat().map(row=>row[1]*100);
 const lo=Math.floor(Math.min(...values)),hi=Math.ceil(Math.max(...values));
 const l=39,r=w-16,t=17,b=h-42,x=a=>l+(a-0.5)/0.5*(r-l),y=v=>b-(b-t)*(v-lo)/(hi-lo);
 const line=(a,p,k,j,color)=>{c.strokeStyle=color;c.beginPath();c.moveTo(a,p);c.lineTo(k,j);c.stroke()};
 c.font='12px -apple-system, Arial, sans-serif';c.lineWidth=1;c.textAlign='right';c.fillStyle='#536a7a';
 for(let n=lo;n<=hi;n++){line(l,y(n),r,y(n),'#e0e8ef');c.fillText(n+'%',l-8,y(n)+4)}
 c.textAlign='center';for(let a=50;a<=100;a+=10)c.fillText(a+'%',x(a/100),b+18);
 c.fillText('Approval rate',(l+r)/2,h-3);
 line(x(rate/100),t,x(rate/100),b,'#9aafbf');
 const ordered=[...models.filter(m=>m[0]!==selected),...models.filter(m=>m[0]===selected)];
 ordered.forEach(([key,,color])=>{
  const rows=strategy[key],chosen=key===selected;
  c.beginPath();rows.forEach((row,i)=>i?c.lineTo(x(row[0]),y(row[1]*100)):c.moveTo(x(row[0]),y(row[1]*100)));
  c.globalAlpha=chosen?1:.55;c.strokeStyle=color;c.lineWidth=chosen?3:1.8;c.lineCap='round';c.stroke();c.globalAlpha=1;
  if(chosen){const row=rows.find(v=>Math.round(v[0]*100)===rate);
   c.beginPath();c.arc(x(row[0]),y(row[1]*100),4.6,0,2*Math.PI);c.fillStyle=color;c.fill();c.lineWidth=1.5;c.strokeStyle='white';c.stroke()}
 });
}
