import { readResult } from "./state/store";
export const samples = {
  grain_net: "GrainNet",
  mini_gpt: "MiniGPT",
  mlp: "MLP",
  cnn_skip: "Residual CNN",
  llama: "Llama · 23.6B",
  bug_shape: "Shape mismatch",
  bug_broadcast: "Broadcast warning",
};
export type Sample = keyof typeof samples;
export async function example(id: Sample) {
  const file = await import(`./fixtures/${id}.json`);
  return readResult(file.default);
}
