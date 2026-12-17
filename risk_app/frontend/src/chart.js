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
