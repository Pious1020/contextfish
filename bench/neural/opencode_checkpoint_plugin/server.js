// OpenCode 2.0.29 checkpoint execution control. Exact request audits are required.
import probe from '../../opencode_probe_plugin.mjs';
import {appendFileSync} from 'node:fs';
import {join} from 'node:path';

export function freezeObservableClock(body, snapshot) {
  const value = structuredClone(body);
  const changes = [];
  if (typeof value.instructions === 'string') {
    value.instructions = value.instructions.replace(/^Today's date: .+$/gm, text => {
      const replacement = `Today's date: ${snapshot.date}`;
      if (replacement !== text) changes.push({kind: 'initial_date', before: text, after: replacement});
      return replacement;
    });
  }
  const remaining = new Map();
  for (const text of snapshot.preservedUpdates ?? []) remaining.set(text, (remaining.get(text) ?? 0) + 1);
  if (Array.isArray(value.input)) value.input = value.input.filter(item => {
    if (item.type !== 'message' || item.role !== 'developer' || typeof item.content !== 'string' ||
        !/^Today's date is now: [A-Za-z]{3} [A-Za-z]{3} \d{2} \d{4}$/.test(item.content)) return true;
    const count = remaining.get(item.content) ?? 0;
    if (count > 0) { remaining.set(item.content, count - 1); return true; }
    changes.push({kind: 'post_checkpoint_date_refresh', before: item.content, after: null});
    return false;
  });
  return {body: value, changes};
}

export default {
  id: 'contextfish-checkpoint-audit',
  async setup(ctx) {
    await probe.setup(ctx);
    await ctx.session.hook('model.request', event => {
      // Reassert routing for every fork/request, including a cached model route.
      event.baseURL = ctx.options.proxy;
      event.headers['x-contextfish-session-id'] = event.sessionID;
      appendFileSync(join(ctx.options.evidence, 'checkpoint-routing.jsonl'), JSON.stringify({
        type: 'model_request_routed', sessionID: event.sessionID,
      }) + '\n');
    });
    const clock = ctx.options.observableClockSnapshot;
    if (clock) {
      if (!/^[A-Za-z]{3} [A-Za-z]{3} \d{2} \d{4}$/.test(clock.date)) throw new Error('Explicit captured observable date required');
      let clockRequest = 0;
      await ctx.session.hook('http.request', async event => {
        const native = await event.request.clone().json();
        const frozen = freezeObservableClock(native, clock);
        clockRequest++;
        appendFileSync(join(ctx.options.evidence, 'checkpoint-clock.jsonl'), JSON.stringify({
          type: 'observable_checkpoint_clock', sessionID: event.sessionID, request: clockRequest,
          date: clock.date, changes: frozen.changes,
          elapsed_time_policy: 'real wall/CPU time remains measured; only model-visible built-in calendar state is frozen',
        }) + '\n');
        if (frozen.changes.length) {
          appendFileSync(join(ctx.options.evidence, 'checkpoint-clock-native.jsonl'), JSON.stringify({
            sessionID: event.sessionID, request: clockRequest, body: native,
          }) + '\n');
          event.request = new Request(event.request, {body: JSON.stringify(frozen.body)});
        }
      });
    }
    const controls = new Set(ctx.options.resumeControlTexts ?? []);
    if (!controls.size || [...controls].some(t => !t.startsWith('[CONTEXTFISH INTERNAL RESUME '))) {
      throw new Error('Explicit checkpoint execution controls required');
    }
    await ctx.session.hook('context', (event) => {
      let removed = 0;
      event.messages = event.messages.filter(message => {
        if (message.role !== 'user') return true;
        const text = typeof message.content === 'string' ? message.content :
          (message.content ?? []).map(p => p.type === 'text' ? p.text : '').join('');
        if (!controls.has(text)) return true;
        removed++;
        return false;
      });
      appendFileSync(join(ctx.options.evidence, 'checkpoint-controls.jsonl'), JSON.stringify({
        type: 'execution_controls_filtered', sessionID: event.sessionID, removed,
        remainingMessages: event.messages.length,
      }) + '\n');
    });
  },
};
