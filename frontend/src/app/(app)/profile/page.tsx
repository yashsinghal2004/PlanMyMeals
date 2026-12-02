"use client";

import { useState, type FormEvent } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api, ApiError } from "@/lib/api";
import { label } from "@/lib/format";
import type { Profile, Targets } from "@/lib/types";
import { Button } from "@/components/ui/button";
import { Card, CardTitle } from "@/components/ui/card";
import { ErrorText, Field, Input, Select } from "@/components/ui/field";

const ALLERGENS = ["gluten", "dairy", "nuts", "peanuts", "soy", "egg", "fish", "shellfish"];
const ACTIVITY = ["sedentary", "light", "moderate", "very_active", "extra_active"];

function ProfileForm({ profile }: { profile: Profile }) {
  const qc = useQueryClient();
  const [saved, setSaved] = useState(false);
  const save = useMutation({
    mutationFn: (body: Record<string, unknown>) => api<Profile>("/profile", { method: "PUT", body: JSON.stringify(body) }),
    onSuccess: () => {
      setSaved(true);
      return qc.invalidateQueries();
    },
  });

  function onSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setSaved(false);
    const f = new FormData(e.currentTarget);
    const num = (k: string) => (f.get(k) ? Number(f.get(k)) : undefined);
    const str = (k: string) => (f.get(k) ? String(f.get(k)) : undefined);
    save.mutate({
      age: num("age"),
      sex: str("sex"),
      weight_kg: num("weight_kg"),
      height_cm: num("height_cm"),
      activity_level: str("activity_level"),
      goal_type: str("goal_type"),
      diet: str("diet"),
      allergies: f.getAll("allergies").map(String),
    });
  }

  return (
    <form onSubmit={onSubmit} className="grid gap-4 sm:grid-cols-2">
      <Field label="Age">
        <Input name="age" type="number" min={10} max={100} defaultValue={profile.age ?? ""} />
      </Field>
      <Field label="Sex">
        <Select name="sex" defaultValue={profile.sex ?? ""}>
          <option value="">Select…</option>
          <option value="male">Male</option>
          <option value="female">Female</option>
        </Select>
      </Field>
      <Field label="Weight (kg)">
        <Input name="weight_kg" type="number" step="0.1" min={30} max={300} defaultValue={profile.weight_kg ?? ""} />
      </Field>
      <Field label="Height (cm)">
        <Input name="height_cm" type="number" step="0.1" min={120} max={230} defaultValue={profile.height_cm ?? ""} />
      </Field>
      <Field label="Activity level">
        <Select name="activity_level" defaultValue={profile.activity_level ?? ""}>
          <option value="">Select…</option>
          {ACTIVITY.map((a) => (
            <option key={a} value={a}>
              {label(a)}
            </option>
          ))}
        </Select>
      </Field>
      <Field label="Goal">
        <Select name="goal_type" defaultValue={profile.goal_type ?? ""}>
          <option value="">Select…</option>
          <option value="lose">Lose weight</option>
          <option value="maintain">Maintain</option>
          <option value="gain">Gain weight</option>
        </Select>
      </Field>
      <Field label="Diet">
        <Select name="diet" defaultValue={profile.diet}>
          <option value="omnivore">Omnivore</option>
          <option value="vegetarian">Vegetarian</option>
          <option value="vegan">Vegan</option>
        </Select>
      </Field>
      <fieldset className="sm:col-span-2">
        <legend className="mb-1 text-sm font-medium text-slate-700">Allergies</legend>
        <div className="flex flex-wrap gap-3">
          {ALLERGENS.map((a) => (
            <label key={a} className="flex items-center gap-1.5 text-sm">
              <input type="checkbox" name="allergies" value={a} defaultChecked={profile.allergies.includes(a)} />
              {label(a)}
            </label>
          ))}
        </div>
      </fieldset>
      <div className="space-y-3 sm:col-span-2">
        <ErrorText>{save.error instanceof ApiError ? save.error.message : save.isError ? "Couldn't save." : undefined}</ErrorText>
        {saved && <p role="status" className="text-sm text-brand-700">Saved.</p>}
        <Button type="submit" disabled={save.isPending}>
          {save.isPending ? "Saving…" : "Save profile"}
        </Button>
      </div>
    </form>
  );
}

export default function ProfilePage() {
  const profile = useQuery({ queryKey: ["profile"], queryFn: () => api<Profile>("/profile") });
  const targets = useQuery({
    queryKey: ["targets"],
    queryFn: () => api<Targets>("/profile/targets"),
    retry: false, // 409 simply means the profile is not complete yet
  });

  if (profile.isPending) return <p className="text-slate-500">Loading…</p>;
  if (profile.isError) return <p role="alert" className="text-red-600">Couldn&apos;t load your profile.</p>;

  return (
    <div className="grid gap-5 md:grid-cols-3">
      <Card className="md:col-span-2">
        <CardTitle>Your details</CardTitle>
        <ProfileForm key={JSON.stringify(profile.data)} profile={profile.data} />
      </Card>
      <Card className="h-fit">
        <CardTitle>Daily targets</CardTitle>
        {targets.data ? (
          <dl className="space-y-1 text-sm">
            <div className="flex justify-between"><dt>Calories</dt><dd className="font-semibold">{targets.data.calories} kcal</dd></div>
            <div className="flex justify-between"><dt>Protein</dt><dd>{targets.data.protein_g} g</dd></div>
            <div className="flex justify-between"><dt>Carbs</dt><dd>{targets.data.carbs_g} g</dd></div>
            <div className="flex justify-between"><dt>Fat</dt><dd>{targets.data.fat_g} g</dd></div>
            {targets.data.adjustments.map((a) => (
              <p key={a} className="pt-2 text-xs text-slate-500">{a}</p>
            ))}
          </dl>
        ) : (
          <p className="text-sm text-slate-600">Fill in age, sex, weight, height, activity and goal to see your targets.</p>
        )}
      </Card>
    </div>
  );
}
