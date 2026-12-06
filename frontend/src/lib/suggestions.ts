/** One-tap follow-ups shown under the latest reply, chosen from what the assistant just did. */
export interface Chip {
  label: string;
  send?: string; // sent as a message right away
  fill?: string; // put in the box for the user to finish
}

const PLAN: Chip = {
  label: "Make me a meal plan",
  send: "Make me a meal plan",
};
const LOG: Chip = { label: "Log what I ate", fill: "I had " };
const TODAY: Chip = {
  label: "How am I doing today?",
  send: "How am I doing today?",
};
const NEXT: Chip = {
  label: "What should I eat next?",
  send: "What should I eat next?",
};
const LOSE: Chip = {
  label: "How can I lose weight?",
  send: "How can I lose weight?",
};

export function suggestionsFor(tools: string[] | undefined): Chip[] {
  const last = (tools ?? [])[(tools ?? []).length - 1];
  switch (last) {
    case "update_profile":
      return [PLAN, LOSE, TODAY];
    case "make_meal_plan":
      return [LOG, NEXT];
    case "log_meal":
    case "undo_last_log":
      return [TODAY, NEXT];
    case "get_progress":
    case "suggest_foods":
    case "food_info":
    case "compare_foods":
      return [PLAN, LOG];
    case "get_targets":
    case "nutrition_knowledge":
      return [PLAN, LOG];
    default:
      return [TODAY, PLAN, LOG];
  }
}
