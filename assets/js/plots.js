/* Published plot renderer. Table 1 is rendered by paper-kit from the page content. */
(() => {
  'use strict';
  const root = document.documentElement;
  if (root.hasAttribute('data-plots-initialized')) return;
  root.setAttribute('data-plots-initialized', '');
  const $ = id => document.getElementById(id);
  const script = document.currentScript;
  const isKo = root.lang === 'ko';

  const make = (tag, text, cls) => {
    const el = document.createElement(tag);
    if (text !== undefined) el.textContent = text;
    if (cls) el.className = cls;
    return el;
  };
  function table(id, data) {
    const wrap=make('div',undefined,'table-wrap'), t=make('table',undefined,'results');
    wrap.tabIndex=0; wrap.setAttribute('role','region'); wrap.setAttribute('aria-label',data.caption);
    t.append(make('caption',data.caption));
    const head=make('thead'), hr=make('tr');
    data.columns.forEach(c => {const th=make('th',c);th.scope='col';hr.append(th);});head.append(hr);t.append(head);
    const body=make('tbody');
    data.rows.forEach(row => {
      const tr=make('tr',undefined,row[0].startsWith('PaveSplat')?'ours':'');
      if (data.groupBreakBefore?.includes(row[0])) tr.classList.add('group-start');
      row.forEach((cell,i) => {const td=make(i===0?'th':'td',cell);if(i===0)td.scope='row';tr.append(td);}); body.append(tr);
    });
    t.append(body);wrap.append(t);$(id).append(wrap);
  }
  // Poster plots: redrawn at the container's pixel width so labels keep their CSS size on phones.
  const PLOT_STYLES = {
    pave:{stroke:'accent', text:'accent', width:3.5, marker:'circle', size:6.5},
    surf:{stroke:'compare-text', text:'compare-text', width:2.6, marker:'square', size:5.5},
    depth:{stroke:'series-other-text', text:'series-other-text', width:2.2, dash:'8 5', marker:'triangle', size:6.5},
    mv:{stroke:'series-other-text', text:'series-other-text', width:2, dash:'1 5', marker:'diamond', size:5.5},
    tran:{stroke:'series-other-text', text:'series-other-text', width:2, dash:'1 5', marker:'pentagon', size:5.5}
  };
  function marker(kind, x, y, s) {
    const points = {
      triangle:[[0,-1.2],[1.05,.65],[-1.05,.65]], diamond:[[0,-1.25],[1.05,0],[0,1.25],[-1.05,0]],
      pentagon:[0,1,2,3,4].map(k=>[Math.cos((k*72-90)*Math.PI/180),Math.sin((k*72-90)*Math.PI/180)])
    }[kind];
    if (kind === 'circle') return ['circle',{cx:x,cy:y,r:s}];
    if (kind === 'square') return ['rect',{x:x-s,y:y-s,width:2*s,height:2*s}];
    return ['polygon',{points:points.map(([px,py])=>`${x+px*s},${y+py*s}`).join(' ')}];
  }
  function plot(host, key, spec, scales) {
    const svgNS='http://www.w3.org/2000/svg';
    const node=(parent,tag,attrs,text)=>{const el=document.createElementNS(svgNS,tag);Object.entries(attrs).forEach(([k,v])=>el.setAttribute(k,v));if(text!==undefined)el.textContent=text;parent.append(el);return el;};
    const unit=spec.unit==='%'?'%':' '+spec.unit;
    let drawnWidth=0;
    function draw() {
      const width=Math.max(260,Math.round(host.clientWidth)), height=spec.height;
      if (width===drawnWidth) return;
      drawnWidth=width;
      const nameW=84, valueW=spec.labels.some(l=>l.value)?54:0;
      const left=54, right=width-12-nameW-valueW, top=10, bottom=height-36;
      const scaleY=v=>spec.log?Math.log10(v):v;
      const y=v=>bottom-(bottom-top)*(scaleY(v)-scaleY(spec.ymin))/(scaleY(spec.ymax)-scaleY(spec.ymin));
      const x=i=>left+(right-left)*(i+.25)/3.5;
      const svg=document.createElementNS(svgNS,'svg');
      Object.entries({viewBox:`0 0 ${width} ${height}`,width,height,role:'img','aria-labelledby':`plot-${key}-title plot-${key}-desc`,'data-plot':key}).forEach(([k,v])=>svg.setAttribute(k,v));
      node(svg,'title',{id:`plot-${key}-title`},spec.title);
      node(svg,'desc',{id:`plot-${key}-desc`},spec.series.map(s=>`${s.method}: ${s.values.join(', ')}${unit}`).join('; ')+` at ${scales.join(', ')}. Source: ${spec.source}.`);
      spec.ticks.forEach(t=>{node(svg,'path',{d:`M${left} ${y(t)}H${right}`,class:'grid'});node(svg,'text',{x:left-8,y:y(t)+4.5,'text-anchor':'end',class:'tick'},String(t));});
      scales.forEach((s,i)=>{node(svg,'path',{d:`M${x(i)} ${top}V${bottom}`,class:'grid'});node(svg,'text',{x:x(i),y:bottom+20,'text-anchor':'middle',class:'tick'},s);});
      node(svg,'path',{d:`M${left} ${top}V${bottom}H${right}`,class:'axis'});
      node(svg,'text',{x:0,y:0,transform:`translate(15 ${(top+bottom)/2}) rotate(-90)`,'text-anchor':'middle',class:'axis-label'},spec.ylabel);
      for (const series of spec.series) {
        const style=PLOT_STYLES[series.style], colour=`var(--${style.stroke})`, values=series.values.map(Number);
        const line=node(svg,'polyline',{points:values.map((v,i)=>`${x(i)},${y(v)}`).join(' '),fill:'none',stroke:colour,'stroke-width':style.width,'stroke-linecap':'round','stroke-linejoin':'round','data-method':series.method});
        if (style.dash) line.setAttribute('stroke-dasharray',style.dash);
        values.forEach((v,i)=>{const [tag,attrs]=marker(style.marker,x(i),y(v),style.size);node(svg,tag,{...attrs,fill:colour,class:'marker','stroke-width':1.5});});
      }
      for (const label of spec.labels) {
        const series=spec.series.find(s=>s.method===label.method), style=PLOT_STYLES[series.style], colour=`var(--${style.text})`;
        const end=y(Number(series.values.at(-1))), row=y(label.row);
        node(svg,'path',{d:`M${x(3)+9} ${end}L${right+6} ${row}`,stroke:colour,'stroke-width':1,fill:'none'});
        node(svg,'text',{x:right+9,y:row+4.5,fill:colour,class:'end','data-role':'name'},label.method);
        if (label.value) node(svg,'text',{x:right+9+nameW,y:row+4.5,fill:colour,class:'end','data-role':'value'},label.value);
      }
      host.replaceChildren(svg);
    }
    draw();
    if ('ResizeObserver' in window) new ResizeObserver(draw).observe(host);
    else window.addEventListener('resize',draw);
  }
  function coverage(data) {
    const target=$('coverage'), floor=.0001, ceiling=10;
    const svgNS='http://www.w3.org/2000/svg';
    const node=(tag,attrs,text) => {const el=document.createElementNS(svgNS,tag);Object.entries(attrs).forEach(([k,v])=>el.setAttribute(k,v));if(text!==undefined)el.textContent=text;return el;};
    const svg=node('svg',{viewBox:'0 0 660 350',role:'img','aria-labelledby':'coverage-title coverage-description',class:'chart'});
    svg.append(node('title',{id:'coverage-title'},'Coverage holes: per-scene median, IQR band'),node('desc',{id:'coverage-description'},'Black-hole pixels (%) on a log axis across render scales. Values below '+floor+'% are clamped for display; the data table reports unclamped medians and means.'));
    const left=80, top=44, width=530, height=216;
    const x=i=>left+width*i/(data.scales.length-1);
    const y=value=>top+height*(Math.log10(ceiling)-Math.log10(Math.max(floor,value)))/(Math.log10(ceiling)-Math.log10(floor));
    svg.append(node('text',{x:left,y:20},'Black-hole pixels (%) · log axis'));
    for (let exponent=-4;exponent<=1;exponent++) {
      const tick=10**exponent, py=y(tick);
      svg.append(node('path',{d:`M${left} ${py}H${left+width}`,class:'grid-line'}),node('text',{x:left-10,y:py+4,'text-anchor':'end'},tick.toFixed(Math.max(0,-exponent))));
    }
    svg.append(node('path',{d:`M${left} ${top}V${top+height}H${left+width}`,class:'axis'}));
    data.scales.forEach((scale,i)=>svg.append(node('text',{x:x(i),y:282,'text-anchor':'middle'},scale+'×')));
    svg.append(node('text',{x:left+width/2,y:305,'text-anchor':'middle'},'Render scale'));
    const methods=[['PaveSplat','accent','none'],['SurfSplat','compare-text','8 4'],['DepthSplat','series-other-text','2 4']];
    // Bands are drawn first so all median lines remain visible above their fills.
    methods.forEach(([method,token])=>{
      const series=data[method];
      const high=series.black_p75.map((v,i)=>[x(i),y(v*100)]);
      const low=series.black_p25.map((v,i)=>[x(i),y(v*100)]).reverse();
      svg.append(node('polygon',{points:[...high,...low].map(p=>p.join(',')).join(' '),fill:`var(--${token})`,class:'iqr-band'}));
    });
    methods.forEach(([method,token,dash],i)=>{
      const values=data[method].black_med, color=`var(--${token})`;
      const line=node('polyline',{points:values.map((v,j)=>`${x(j)},${y(v*100)}`).join(' '),class:'series','data-method':method,stroke:color,'stroke-dasharray':dash});
      line.append(node('title',{},method+' per-scene median'));svg.append(line);
      values.forEach((v,j)=>svg.append(node('circle',{cx:x(j),cy:y(v*100),r:3,fill:color})));
      const lx=left+i*183;
      svg.append(node('path',{d:`M${lx} 333h22`,class:'legend-line',stroke:color,'stroke-dasharray':dash}));
      svg.append(node('text',{x:lx+28,y:337},method+(method==='SurfSplat'?'‡':'')));
    });
    target.tabIndex=0;target.setAttribute('role','region');target.setAttribute('aria-label','Coverage chart, scroll horizontally on small screens');
    target.append(svg);
    $('coverage-note').textContent=`per-scene median, IQR band. Values below ${floor}% (including zeros at 1×) are clamped to ${floor}% for log display only. Table values are unclamped. ‡ same-recipe reproduction.`;
    const rows=[];
    methods.forEach(([method])=>data.scales.forEach((scale,i)=>rows.push([
      method+(method==='SurfSplat'?'‡':''),scale+'×',...['black_med','black','black_p25','black_p75'].map(k=>(data[method][k][i]*100).toFixed(6))
    ])));
    table('coverage-table',{caption:'main Fig. 4a — Per-scene medians, means and quartiles in percent, rounded to six decimal places. ‡ same-recipe reproduction.',columns:['Method','Scale','Median (%)','Mean (%)','p25 (%)','p75 (%)'],rows});
  }
  // English -> Korean, keyed by the exact strings the renderer and data/*.json produce.
  const KO = {
    'Method': '방법',
    'Scale': '배율',
    'Median (%)': '중앙값 (%)',
    'Mean (%)': '평균 (%)',
    'main Fig. 4a — Per-scene medians, means and quartiles in percent, rounded to six decimal places. ‡ same-recipe reproduction.':
      '본문 그림 4a — 장면별 중앙값, 평균, 사분위수(%)이며 소수점 여섯째 자리까지 반올림했습니다. ‡ 동일 레시피 재현.',
    'Coverage holes: per-scene median, IQR band': '커버리지 구멍: 장면별 중앙값, IQR 띠',
    'Black-hole pixels (%) on a log axis across render scales. Values below 0.0001% are clamped for display; the data table reports unclamped medians and means.':
      '렌더 배율에 따른 black-hole 픽셀 비율(%)을 로그 축에 나타냅니다. 0.0001% 미만 값은 표시할 때만 고정하며 데이터 표에는 고정하지 않은 중앙값과 평균을 싣습니다.',
    'Black-hole pixels (%) · log axis': 'Black-hole 픽셀 (%) · 로그 축',
    'Render scale': '렌더 배율',
    'per-scene median, IQR band. Values below 0.0001% (including zeros at 1×) are clamped to 0.0001% for log display only. Table values are unclamped. ‡ same-recipe reproduction.':
      '장면별 중앙값, IQR 띠. 0.0001% 미만 값(1×의 zero 값 포함)은 로그 축 표시를 위해서만 0.0001%로 고정합니다. 표의 값은 고정하지 않았습니다. ‡ 동일 레시피 재현.',
    'Coverage chart, scroll horizontally on small screens': '커버리지 차트, 작은 화면에서는 가로로 스크롤하세요',
    'RealEstate10K PSNR (dB) versus render scale': 'RealEstate10K 렌더 배율에 따른 PSNR (dB)',
    'Zero-shot DL3DV PSNR (dB) versus render scale, trained on RealEstate10K':
      'Zero-shot DL3DV 렌더 배율에 따른 PSNR (dB), RealEstate10K로 학습',
    'Coverage holes (% of pixels, log axis) versus render scale': '렌더 배율에 따른 커버리지 구멍 (픽셀의 %, 로그 축)',
    'holes (% of pixels)': '구멍 (픽셀의 %)',
  };
  const SOURCES = {'main Tab. 1': '본문 표 1', 'main Tab. 2': '본문 표 2',
    'supp Tab. 3 (mean, ε = 0.02)': '보충 자료 표 3 (평균, ε = 0.02)'};
  const PATTERNS = [
    // coverage chart: the <title> of each median line
    [/^(.+) per-scene median$/, (_, m) => `${m} 장면별 중앙값`],
    // poster plot <desc>: "<method>: <values>; ... at <scales>. Source: <source>."
    [/^(.+) at (.+)\. Source: (.+)\.$/, (_, series, scales, source) => `${series} (배율 ${scales}). 출처: ${SOURCES[source] || source}.`],
  ];
  const ko = en => {
    if (Object.hasOwn(KO, en)) return KO[en];
    for (const [re, to] of PATTERNS) if (re.test(en)) return en.replace(re, to);
    return null;
  };

  const paint = (host, selector) => {
    if (!isKo) return;
    host.querySelectorAll(selector).forEach(el => {
      const k = ko(el.textContent);
      if (k !== null) el.textContent = k;
    });
  };

  async function read(path) {
    const response = await fetch(new URL(path, script.src));
    if (!response.ok) throw new Error('Plot manifest unavailable');
    return response.json();
  }

  async function render() {
    const keys = ['re10k', 'dl3dv', 'holes'];
    const hosts = keys.map(key => $(`plot-${key}`));
    const chart = $('coverage');
    if (!chart || hosts.some(host => !host)) return;
    const [poster, medians] = await Promise.all([
      read('../../data/poster.json'), read('../../data/coverage.json'),
    ]);
    // A malformed manifest must leave the same fallback as a failed request.
    const values = (series, size) => Array.isArray(series) && series.length === size &&
      series.every(value => (typeof value === 'number' || typeof value === 'string' && value.trim()) &&
        Number.isFinite(Number(value)));
    if (poster?.scales?.length !== 4 || !Array.isArray(poster.scales) ||
        !poster.scales.every(scale => typeof scale === 'string') || keys.some(key => {
          const spec = poster.plots?.[key];
          return !spec || !Array.isArray(spec.ticks) || !Array.isArray(spec.series) || !spec.series.length ||
            !Array.isArray(spec.labels) || !spec.labels.length ||
            ![spec.height, spec.ymin, spec.ymax].every(Number.isFinite) || spec.ymax <= spec.ymin ||
            !spec.series.every(row => Object.hasOwn(PLOT_STYLES, row?.style) && typeof row.method === 'string' &&
              values(row.values, 4)) ||
            !spec.labels.every(label => Number.isFinite(label?.row) && spec.series.some(row => row.method === label.method));
        }) || !values(medians?.scales, 4) || ['PaveSplat', 'SurfSplat', 'DepthSplat'].some(method =>
          ['black_med', 'black', 'black_p25', 'black_p75'].some(key => !values(medians[method]?.[key], 4)))) return;

    hosts.forEach((host, index) => {
      const key = keys[index];
      host.classList.add('pk-plot');
      if (isKo) new MutationObserver(() => paint(host, 'title, desc, .axis-label')).observe(host, { childList: true });
      plot(host, key, poster.plots[key], poster.scales);
      paint(host, 'title, desc, .axis-label');
    });
    const note = make('p');
    note.id = 'coverage-note';
    const disclosure = make('details');
    disclosure.id = 'coverage-details';
    const caption = make('summary', isKo ? '커버리지 데이터: 중앙값과 평균' : 'Coverage data: medians and means');
    const tableHost = make('div');
    tableHost.id = 'coverage-table';
    disclosure.append(caption, tableHost);
    chart.querySelector('.slot-box')?.remove();
    chart.after(note, disclosure);
    coverage(medians);
    paint(chart, 'title, desc, text');
    paint(disclosure, 'caption, thead th');
    if (isKo) {
      note.textContent = ko(note.textContent) ?? note.textContent;
      const regions = [chart, tableHost.querySelector('[aria-label]')];
      regions.forEach(region => {
        const label = region.getAttribute('aria-label');
        region.setAttribute('aria-label', ko(label) ?? label);
      });
    }
    root.dataset.plotsReady = 'true';
  }

  // The fallback remains visible when either request fails.
  render().catch(() => {});
})();
