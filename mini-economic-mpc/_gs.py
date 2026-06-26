import os
base = r"F:\nano-everything\mini-complex-control-theory\17. mini-model-predictive-control\mini-economic-mpc"
def W(rel, content):
    p = os.path.join(base, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f: f.write(content)
    print(f"OK {rel} ({len(content)}c)")
W("src/empc_dynamics.c", open(os.path.join(base,"include/empc_core.h")).read()[:1])
print("test done")
