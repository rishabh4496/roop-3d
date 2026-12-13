// The engine settings the palette can jump to by name, read from the engine's own schema
// (GET /api/v1/system/capabilities `legal_parameter_bounds`, the schema Settings renders from).
import { useStudio } from '../engine/studio';
import { SETTING_GROUPS, settingLabel, groupOf } from '../screens/settingsModel';

/** [{ key, label, section }] in the order Settings shows them. */
export function settingsCatalog() {
  const props = useStudio.getState().caps?.legal_parameter_bounds?.properties || {};
  return Object.keys(props)
    .map((key) => ({ key, label: settingLabel(key, props[key]), section: SETTING_GROUPS.find((g) => g.id === groupOf(key))?.label || '' }));
}
