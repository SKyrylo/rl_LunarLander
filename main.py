import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from utils import experimental_env_info, evaluate_agent, model_to_hub
import json


def main(config):
    # Get some useful info about the environment
    experimental_env_info()

    # Create environment for lunar lander
    env = make_vec_env("LunarLander-v3", n_envs=16)

    # Instantiate the agent
    model = PPO('MlpPolicy', env, verbose=1)

    # Train the agent
    model.learn(total_timesteps=1e6)

    # Save the model
    model_name = config['save_model_name']
    model.save(model_name)

    # Evaluate the model
    evaluate_agent(model, config['n_eval_episodes'], config['deterministic'])

    repo_id = f"{config['hf_username']}/{config['save_model_name']}"
    model_to_hub(model, repo_id, config['hf_token'])


if __name__ == "__main__":
    with open('config.json', 'r') as file:
        config = json.load(file)

    main(config)
