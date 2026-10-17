// OpenCode 2.0.29 native-model hook. Opt-in per disposable workspace.
import { appendFileSync } from 'node:fs';
import { join } from 'node:path';

export default {
  id: 'contextfish-post-search-probe',
  async setup(ctx) {
    const {evidence, proxy, modelID = 'muse-spark-1.3-contributor-free'} = ctx.options;
    const log = (event) => appendFileSync(join(evidence, 'boundary.jsonl'), JSON.stringify({time: Date.now(), ...event}) + '\n');
    log({type: 'plugin_loaded'});
    await ctx.model.transform((models) => {
      const model = models.get('opencode', modelID);
      if (!model) throw new Error('Requested native model is unavailable');
      log({type: 'native_model', id: model.id, provider: model.providerID, package: model.package, upstream: model.settings?.baseURL});
      models.update('opencode', modelID, (draft) => {
        draft.settings = {...draft.settings, baseURL: proxy};
      });
    });
  },
};
