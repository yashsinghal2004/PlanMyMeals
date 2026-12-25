/** Shown wherever food values are: the bundled catalogue is sample data, so nothing here establishes safety. */
export function SampleDataNote() {
  return (
    <p className="text-xs text-slate-500" data-testid="sample-data-note">
      Food values are unverified sample data. Allergen lists may be incomplete, so check ingredients yourself.
    </p>
  );
}
