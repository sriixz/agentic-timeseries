"""Autonomous agent-generated Informer config."""


def informer_config(trial):
    return {
        'input_size': trial.suggest_categorical("input_size", [12, 16, 24, 32]),
        'hidden_size': trial.suggest_categorical("hidden_size", [16, 32, 64]),
        'conv_hidden_size': trial.suggest_categorical("conv_hidden_size", [32, 64, 128]),
        'n_head': trial.suggest_categorical("n_head", [1, 2, 4]),
        'encoder_layers': trial.suggest_categorical("encoder_layers", [2, 3]),
        'decoder_layers': trial.suggest_categorical("decoder_layers", [1, 2]),
        'dropout': trial.suggest_float("dropout", 0.0, 0.25, log=False),
        'learning_rate': trial.suggest_float("learning_rate", 5e-05, 0.001, log=True),
        'max_steps': trial.suggest_categorical("max_steps", [600, 1000, 1500]),
        'batch_size': trial.suggest_categorical("batch_size", [8, 16, 32]),
        'random_seed': 4,
        'scaler_type': 'standard',
    }
