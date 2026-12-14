import { useState } from 'react';
import { Crosshair, Pause, Play, ScanLine } from 'lucide-react';

export const DAMAGE_CLASSES = [
  { code: 'D00', title: 'Longitudinal crack', short: 'Longitudinal', color: '#5b9ef5', description: 'Cracks running parallel to the road. Often associated with repeated traffic loading and joint fatigue.', path: 'M215 210 l-8 25 10 18 -16 30 7 22 -14 32' },
  { code: 'D10', title: 'Transverse crack', short: 'Transverse', color: '#c6a0ff', description: 'Cracks crossing the pavement. Temperature changes and ageing can cause the road surface to contract.', path: 'M285 250 l20 -8 18 12 20 -5 23 13' },
  { code: 'D20', title: 'Alligator crack', short: 'Alligator', color: '#f6b65d', description: 'A network of interconnected cracks. This pattern can indicate fatigue and deeper structural distress.', path: 'M275 325 l18 -12 19 8 14 20 -12 20 -23 -5 -16 -17 18 -12 21 14 -18 15 M294 313 l-1 13 M314 340 l12 1' },
  { code: 'D40', title: 'Pothole', short: 'Pothole', color: '#f37b89', description: 'A depression in the pavement caused by surface breakdown. Review its depth and location before prioritising repairs.', path: 'M170 374 q25 -18 46 0 l-1 17 q-25 17 -49 -1 Z' },
];

export default function RoadScan() {
  const [active, setActive] = useState(0);
  const [paused, setPaused] = useState(false);
  const selected = DAMAGE_CLASSES[active];
  return <div className={`road-scan ${paused ? 'scan-paused' : ''}`}>
    <div className="scan-toolbar"><span><ScanLine size={15} /> Illustrated damage classes</span></div>
    <div className="scan-scene">
      <svg viewBox="0 0 520 440" role="img" aria-label={`Illustrated road showing ${selected.title.toLowerCase()}, selected for demonstration`}>
        <defs><linearGradient id="roadSurface" x1="0" y1="0" x2="0" y2="1"><stop stopColor="#243b3b" /><stop offset="1" stopColor="#102323" /></linearGradient><linearGradient id="scanBeam" x1="0" y1="0" x2="0" y2="1"><stop stopColor="#68e6b6" stopOpacity="0" /><stop offset="1" stopColor="#68e6b6" stopOpacity=".24" /></linearGradient><pattern id="scanGrid" width="26" height="26" patternUnits="userSpaceOnUse"><path d="M26 0H0V26" fill="none" stroke="#5f9a8b" strokeOpacity=".1" /></pattern></defs>
        <rect width="520" height="440" fill="url(#scanGrid)" />
        <path d="M191 75 L329 75 506 440 14 440Z" fill="#25443a" />
        <path d="M204 75 L316 75 460 440 60 440Z" fill="url(#roadSurface)" stroke="#608b7c" strokeWidth="1" />
        <path d="M209 75 L77 440 M311 75 L443 440" stroke="#b1c7ae" strokeWidth="2" opacity=".7" />
        <path d="M260 90V114 M260 132V165 M260 190V238 M260 277V335 M260 383V440" stroke="#e1ddb3" strokeWidth="3" opacity=".7" />
        <path d="M0 75H520 M0 440H520" stroke="#66ab92" strokeOpacity=".2" />
        {[0,1,2,3].map(i => <g key={i} className={`road-defect ${active === i ? 'selected' : ''}`} style={{ color: DAMAGE_CLASSES[i].color }}><path d={DAMAGE_CLASSES[i].path} fill={i === 3 ? '#071515' : 'none'} stroke="currentColor" strokeWidth="2" /><rect x={[177,277,265,157][i]} y={[201,230,303,357][i]} width={[59,102,73,72][i]} height={[145,47,65,57][i]} rx="3" fill="currentColor" fillOpacity=".05" stroke="currentColor" strokeDasharray={active === i ? undefined : '4 4'} /><text x={[177,277,265,157][i]} y={[192,221,294,348][i]} fill="currentColor" fontSize="11" fontFamily="monospace">{DAMAGE_CLASSES[i].code}</text></g>)}
        <g className="scan-beam"><path d="M100 0H420L460 80H60Z" fill="url(#scanBeam)" /><path d="M60 80H460" stroke="#7ff2c1" strokeWidth="1.5" /></g>
        <g stroke="#8bbba7" fill="none" strokeWidth="1.5"><path d="M30 55V30H55 M465 30H490V55 M30 385V410H55 M465 410H490V385" /></g>
      </svg>
      <div className="scan-selection" style={{ borderColor: selected.color }}><Crosshair size={17} style={{ color: selected.color }} /><span><small>SELECTED DAMAGE CLASS</small><strong>{selected.title}</strong></span><span className="scan-code" style={{ color: selected.color }}>{selected.code}</span></div>
    </div>
    <div className="scan-controls"><div className="scan-tabs" aria-label="Preview damage class">{DAMAGE_CLASSES.map((item,i) => <button key={item.code} onClick={() => setActive(i)} aria-pressed={active === i} style={{ '--class-color': item.color } as React.CSSProperties}>{item.code}</button>)}</div><button className="scan-pause" onClick={() => setPaused(!paused)} aria-label={paused ? 'Play scan animation' : 'Pause scan animation'}>{paused ? <Play size={15} /> : <Pause size={15} />}</button></div>
    <p className="scan-description">{selected.description}</p>
  </div>;
}
