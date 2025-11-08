import gymnasium as gym
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from huggingface_hub import login


def get_env_info(env):
    print("_____OBSERVATION SPACE_____ \n")
    print("Observation Space Shape", env.observation_space.shape)
    print("Sample observation", env.observation_space.sample()) # Get a random observation


def get_action_space(env):
    print("\n _____ACTION SPACE_____ \n")
    print("Action Space Shape", env.action_space.n)
    print("Action Space Sample", env.action_space.sample()) # Take a random action


def experimental_env_info():
    env = gym.make("LunarLander-v3")
    env.reset()

    get_env_info(env)
    get_action_space(env)


def evaluate_agent(model, n_eval_episodes, deterministic):
    # Create environment for evaluation
    eval_env = Monitor(gym.make("LunarLander-v3"))

    # Eval the model
    mean_reward, std_reward = evaluate_agent(
        model,
        eval_env,
        n_eval_episodes=n_eval_episodes,
        deterministic=deterministic
    )

    # Print the results
    print(f"Mean Reward: {mean_reward}")
    print(f"STD Reward: {std_reward}")


def model_to_hub(
    model,
    repo_id,
    hf_token
):
    login(token=hf_token)
    
    model.push_to_hub(repo_id)
