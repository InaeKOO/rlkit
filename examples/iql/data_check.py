import numpy as np

DATA_FILE = 'rl_data.npz'
data = np.load(DATA_FILE)
actions = data['actions']

print("Actions-Datenform (shape):", actions.shape)
print("Actions-Datentyp (dtype):", actions.dtype)
print("\nEinige Beispiel-Actions:")
print(actions[:10])

# Überprüfen Sie, ob es keine ganzen Zahlen gibt
if np.any(actions != np.floor(actions)):
    print("\n[Warnung] Actions enthalten Nicht-Ganzzahl-Werte!")

# Wertebereich prüfen
min_action = np.min(actions)
max_action = np.max(actions)
print(f"\nMinimaler Action-Wert: {min_action}")
print(f"Maximaler Action-Wert: {max_action}")