import { pct } from "@/lib/format";

export function MacroBar({ name, value, target, unit }: { name: string; value: number; target: number; unit: string }) {
  const width = pct(value, target);
  const over = value > target;
  return (
    <div>
      <div className="mb-1 flex justify-between text-sm">
        <span className="font-medium text-slate-700">{name}</span>
        <span className="text-slate-500">
          {Math.round(value)} / {Math.round(target)} {unit}
        </span>
      </div>
      <div
        role="progressbar"
        aria-label={name}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={width}
        className="h-2 overflow-hidden rounded-full bg-slate-100"
      >
        <div className={`h-full rounded-full ${over ? "bg-amber-500" : "bg-brand-500"}`} style={{ width: `${width}%` }} />
      </div>
    </div>
  );
}
