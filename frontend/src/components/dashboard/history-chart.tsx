import { shortDate } from "@/lib/format";
import type { HistoryDay } from "@/lib/types";

export function HistoryChart({ days, target }: { days: HistoryDay[]; target: number | null }) {
  const max = Math.max(target ?? 0, ...days.map((d) => d.totals.calories), 1);
  return (
    <figure>
      <div className="flex h-40 items-end gap-2" role="img" aria-label="Calories logged per day over the last 7 days">
        {days.map((d) => (
          <div key={d.date} className="flex flex-1 flex-col items-center gap-1">
            <span className="text-xs text-slate-500">{d.totals.calories ? Math.round(d.totals.calories) : ""}</span>
            <div
              className="w-full rounded-t bg-brand-500/80"
              style={{ height: `${(d.totals.calories / max) * 100}%`, minHeight: d.totals.calories ? 4 : 0 }}
            />
            <span className="text-xs text-slate-500">{shortDate(d.date)}</span>
          </div>
        ))}
      </div>
      {target ? <figcaption className="mt-2 text-xs text-slate-400">Daily target: {target} kcal</figcaption> : null}
    </figure>
  );
}
