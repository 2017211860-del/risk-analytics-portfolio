// Local account and batch navigation. Authorization is checked again on the server.
const roles={analyst:'策略分析师',reviewer:'策略复核人',admin:'数据管理员',auditor:'审计员'}
const stageNames={DEV:'开发回测',REVIEW:'等待评审',SHADOW:'影子对照',RECHECK:'超限复查',OBSERVED:'观察达标',PAUSED:'已暂停',RETURNED:'已退回',FAILED:'验证失败'}
let role, batches=[]

function accessForm(configured){
 const form=el('access')
 form.hidden=false
 const options=Object.entries(roles).map(([k,v])=>`<option value="${k}">${v}</option>`).join('')
 const password=(id,label)=>`<label style="white-space:normal">${label}
 <input style="display:block;width:100%;margin:4px 0 10px" type="password" id="${id}" required
 minlength="10" maxlength="128" autocomplete="${configured?'current':'new'}-password"></label>`
 form.innerHTML=`<div style="max-width:510px;margin:12px auto">
 <h2>${configured?'登录本地工作台':'首次使用 · 初始化四个本地账号'}</h2>
 <p>${configured?'建议先以策略分析师登录，提交验证后换复核人账号评审。':
 '请为四个角色设置不同的本地密码，每个至少 10 个字符。请妥善保存，当前版本没有找回功能。系统会自动识别项目自带的合成样本。'}</p>
 <form id="credentials">${configured?`<p><label>账号　<select id="account">${options}</select></label></p>`+password('password','密码'):
 Object.entries(roles).map(([k,v])=>password('new-'+k,v)).join('')}
 <button class="primary">${configured?'登录':'创建账号并进入登录页'}</button></form></div>`
 el('credentials').onsubmit=e=>{
  e.preventDefault()
  guarded(async()=>{
   if(!configured){
    const passwords=Object.fromEntries(Object.keys(roles).map(k=>[k,el('new-'+k).value]))
    await request('/api/auth/setup',passwords)
    accessForm(true)
    return
   }
   const result=await request('/api/auth/login',{name:el('account').value,password:el('password').value})
   sessionStorage.setItem('rpSession',result.token)
   form.replaceChildren()
   form.hidden=true
   await loadBatches()
  })
 }
}

async function openRun(id){
 run=await request('/api/runs/'+id)
 el('floor').value=run.floor_bp/100
 el('cap').value=run.cap_bp/100
 render()
}

async function loadQueue(openFirst){
 const list=await request('/api/runs?batch_id='+el('batches').value)
 const queue=el('queue')
 queue.replaceChildren()
 if(!list.length){
  queue.textContent='本批次暂时没有实验，请先由策略分析师运行分析。'
  return
 }
 if(role==='reviewer')list.sort((a,b)=>Number(b.stage==='REVIEW')-Number(a.stage==='REVIEW'))
 const label=document.createElement('label')
 label.textContent='实验记录　'
 const select=document.createElement('select')
 select.id='recent'
 select.style.maxWidth='55vw'
 for(const x of list){
  select.add(new Option(stageNames[x.stage]+' · '+x.id.slice(0,8)+' · '+x.floor_bp/100+'% / '+x.cap_bp/100+'%',x.id))
 }
 if(run)select.value=run.id
 label.append(select)
 queue.append(label)
 select.onchange=()=>guarded(()=>openRun(select.value))
 if(openFirst)await openRun(list[0].id)
}

async function selectBatch(){
 const b=batches.find(item=>item.id===el('batches').value)
 run=null
 for(const id of ['view','queue','quality'])el(id).replaceChildren()
 el('experiments').hidden=!b||role==='admin'
 el('editor').hidden=role!=='analyst'
 if(!b){
  el('quality').textContent='暂无已冻结的样本，请用数据管理员账号导入合成 CSV。'
  return
 }
 const alert=b.snapshots.some(x=>x.mature<200)?'观察中 · 单月成熟件不足 200 笔':
  b.alert_delta==null?'未触发异动告警':'风险告警 · 首逾变化 '+pp(b.alert_delta)
 el('quality').innerHTML=`<p class="${b.alert_delta==null?'accent':'warn'}">${alert}</p>
 <details><summary>冻结快照与质检结果 · 开发期可见 2 个月</summary>
 <p style="overflow-wrap:anywhere">批次 ${b.id}　·　${b.created} UTC</p>
 ${table('申请月|截止日|申请|通过|成熟|首逾|快照指纹',b.snapshots.map(x=>row([x.month,x.as_of,x.total,x.passed,x.mature,x.bad,x.hash.slice(0,12)])))}
 <small>5 月及 8 月的表现仅在独立验证和影子观察阶段计算展示。</small></details>`
 if(role==='analyst'){
  el('plan').reset()
  await calculate()
 }else if(role!=='admin')await loadQueue(true)
}

async function loadBatches(preferred){
 const result=await request('/api/batches')
 role=result.name
 batches=result.items
 el('identity').textContent=roles[role]
 el('workspace').hidden=false
 el('upload').hidden=role!=='admin'
 el('audit').hidden=role!=='auditor'
 const select=el('batches')
 select.replaceChildren()
 for(const b of batches)select.add(new Option(b.filename+' · '+b.id.slice(0,10),b.id))
 if(preferred)select.value=preferred
 if(role==='auditor'){
  const logs=await request('/api/audit')
  el('audit').innerHTML='<h2>最近 100 条操作记录</h2>'+table('时间 UTC|账号|动作|对象',logs.map(x=>row([x.created,roles[x.actor],x.event,safe(x.subject.slice(0,12))])))
 }
 await selectBatch()
}

el('logout').onclick=()=>guarded(async()=>{
 await request('/api/auth/logout',{})
 sessionStorage.removeItem('rpSession')
 location.reload()
})
el('batches').onchange=()=>guarded(selectBatch)
el('refresh').onclick=()=>guarded(()=>loadBatches(el('batches').value))
el('upload').onsubmit=e=>{
 e.preventDefault()
 guarded(async()=>{
  const file=el('csv').files[0]
  el('receipt').textContent=''
  const params=new URLSearchParams({filename:file.name,covered_until:el('until').value})
  const result=await request('/api/batches?'+params,file)
  el('receipt').textContent=result.duplicate?'该文件已导入，已切回原批次。':'校验通过，新批次已冻结。'
  await loadBatches(result.id)
 })
}
if(location.protocol!=='file:'){
 guarded(async()=>{
  const {configured}=await request('/api/auth/status')
  if(!configured)sessionStorage.removeItem('rpSession')
  if(sessionStorage.getItem('rpSession'))await loadBatches()
  else accessForm(configured)
 })
}
