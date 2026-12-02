/** Hero metric: calories left today as a ring. Over target turns amber instead of silently clamping. */
export function CalorieRing({ eaten, target }: { eaten: number; target: number }) {
  const size = 148;
  const stroke = 12;
  const r = (size - stroke) / 2;
  const c = 2 * Math.PI * r;
  const ratio = target ? Math.min(1, eaten / target) : 0;
  const left = Math.round(target - eaten);
  const over = left < 0;
  return (
    <div className="relative mx-auto" style={{ width: size, height: size }}>
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} className="-rotate-90" aria-hidden>
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" strokeWidth={stroke} className="stroke-slate-200" />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          fill="none"
          strokeWidth={stroke}
          strokeLinecap="round"
          strokeDasharray={c}
          strokeDashoffset={c * (1 - ratio)}
          className={`transition-[stroke-dashoffset] duration-700 ${over ? "stroke-amber-500" : "stroke-brand-500"}`}
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center" role="img" aria-label={over ? `${-left} calories over target` : `${left} calories left`}>
        <span className="text-3xl font-bold tabular-nums">{Math.abs(left)}</span>
        <span className="text-xs text-slate-500">{over ? "kcal over" : "kcal left"}</span>
      </div>
    </div>
  );
}
