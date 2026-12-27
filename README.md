<h2>
<img src="assets/logo.svg" width="500"><br>RL Environments for Musculoskeletal Simulations
</h2>

RL environments built on top of the [Bolt](https://github.com/willwng/bolt) simulator that run entirely on the GPU.

<div float="center">
  <img src="assets/animation.gif" width="700"/>
</div>

## Setup
Requires installation of [Bolt](https://github.com/willwng/bolt) (instructions can be found in the README).

Then, install this repo and its required packages:
```bash
cd msk_envs
python -m pip install -e . -r requirements.txt
```

## Training
We provide example training code based on [FastTD3](https://github.com/younggyoseo/FastTD3),
[SAC](https://github.com/amazon-far/holosoma/tree/main), PPO (hyperparams based on [musclemimic](https://github.com/amathislab/musclemimic)).

Example of starting a training run (for sprint environment, using TD3):
```bash
python -m msk_envs.train sprint --algo td3 --exp-name sprint_td3 env-config:sprinterexp
```

*Note that any additional `env-config.*` parameters must be set at the end*

## Rollouts and visualization
To record an animation, frame data, and a PDF containing analytics:
```bash
python -m msk_envs.record --checkpoint [checkpoint_path] sprint env-config:sprinterexp
```

### Dashboard
The dashboard lists experiments with a `trajectories/` directory under `runs/`.
Recordings are made every several training steps.

<div float="center">
  <img src="assets/webviewer.png" width="700"/>
</div>

Run the dashboard and open [localhost:8000](http://localhost:8000):
```bash
python dashboard/dashboard.py --runs-dir [runs_dir]
```
Use `--geometry-dir` to specify the mesh directory.

### Blender
We include scripts for importing trajectories as Blender animations:
```bash
blender -b -P blender/blender_render.py -- --traj rollouts/animation_0.json.gz --geometry ../bolt/data/geometry --save scene.blend
```

Use `--camera` to select the view and `--no-track` for a plain ground plane. Alternatively, open `blender/blender_render.py` in Blender's
Scripting tab, set `TRAJ_PATH` and `GEOMETRY_PATH` at the top, and run it.

## License
Several RL training scripts of this project are derived from third-party
open-source software. See their respective license.
