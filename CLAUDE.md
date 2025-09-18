# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Robomimic is a framework for robot learning from demonstration, providing offline learning algorithms and standardized datasets for robot manipulation tasks. It uses PyTorch as the core deep learning framework with support for various policy architectures including transformers, RNNs, VAEs, and diffusion models.

## Essential Commands

### Training and Evaluation
```bash
# Train a model (primary entry point)
python robomimic/scripts/train.py --algo bc --dataset /path/to/dataset.hdf5

# Train with custom configuration
python robomimic/scripts/train.py --config /path/to/config.json

# Debug mode (shorter training for testing)
python robomimic/scripts/train.py --algo bc --dataset /path/to/dataset.hdf5 --debug

# Run trained agent
python robomimic/scripts/run_trained_agent.py --agent /path/to/model.pth

# Visualize dataset
python robomimic/scripts/playback_dataset.py --dataset /path/to/dataset.hdf5
```

### Testing (ALWAYS run after code changes)
```bash
# Run all tests
cd tests && bash test.sh

# Test specific algorithms
cd tests && python test_bc.py
cd tests && python test_cql.py
```

### Documentation
```bash
# Build docs
cd docs && make html

# Generate API docs
cd docs && make apidoc
```

## Architecture

### Key Directories
- **`robomimic/algo/`**: Learning algorithms (BC, BCQ, CQL, IRIS, IQL, HBC, TD3-BC, Diffusion Policy)
- **`robomimic/config/`**: Configuration classes with algorithm-specific parameters
- **`robomimic/models/`**: Neural network architectures (policy nets, observation encoders)
- **`robomimic/scripts/`**: Command-line tools and main entry points
- **`robomimic/utils/`**: Utility functions (tensor, torch, observation, loss utilities)

### Algorithm Structure
All algorithms inherit from `PolicyAlgo` and follow this pattern:
- `_create_networks()`: Initialize neural networks
- `process_batch_for_training()`: Prepare data batches
- `train_on_batch()`: Execute training step
- `_forward_training()`, `_compute_losses()`, `_train_step()`: Internal training logic
- `get_action()`: Policy inference
- `log_info()`: Training metrics

### Configuration System
- JSON-based configs with Python config classes (e.g., `BCConfig`, `CQLConfig`)
- Templates in `robomimic/exps/templates/`
- Factory pattern: `@register_algo_factory_func` decorators map configs to classes
- Config locking/unlocking: `with config.values_unlocked():`

## Code Conventions

### Style Guidelines
- **Classes**: PascalCase (`PolicyAlgo`, `BCConfig`)
- **Functions/Variables**: snake_case (`train_on_batch`, `_create_networks`)
- **Private Methods**: Leading underscore (`_forward_training`)
- **Docstrings**: Google/NumPy style with detailed Args/Returns sections
- **Imports**: Absolute imports, grouped by standard/third-party/local

### Common Patterns
- Device management: `.to(device)` and `.float()` conversions
- Tensor utilities: `TensorUtils.to_device()`, `TensorUtils.to_float()`
- Network creation in ModuleDict: `self.nets = nn.ModuleDict()`
- Error handling with detailed messages and assertions

## Development Workflow

### Adding New Algorithms
1. Create `robomimic/algo/{algo_name}.py` inheriting from `PolicyAlgo`
2. Create `robomimic/config/{algo_name}_config.py` with config class
3. Add `@register_algo_factory_func("{algo_name}")` decorator
4. Create JSON template in `robomimic/exps/templates/`
5. Add test file in `tests/test_{algo_name}.py`

### Task Completion Checklist
1. **Always run tests**: `cd tests && bash test.sh`
2. **Algorithm-specific tests**: `cd tests && python test_{algo}.py`
3. **Integration tests**: `cd tests && python test_scripts.py`
4. **Debug mode first**: Use `--debug` flag for quick validation

### Important Notes
- **No automated linting**: Follow existing code patterns manually
- **Installation**: Use `pip install -e .` for development
- **Dataset format**: HDF5 files with specific robomimic structure
- **Debug output**: Models saved to `/tmp/tmp_trained_models` in debug mode
- **GPU support**: CUDA automatically detected and used when available

## Key Files to Understand
- `robomimic/scripts/train.py`: Main training entry point and argument parsing
- `robomimic/algo/algo.py`: Base `PolicyAlgo` class with common functionality
- `robomimic/config/config.py`: Configuration system and factory functions
- `robomimic/utils/torch_utils.py`: PyTorch utilities and device management
- `robomimic/macros.py`: Global constants and environment configuration