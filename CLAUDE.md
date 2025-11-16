# Atropos - Project Overview for AI Assistants

> **Last Updated**: November 2025
> **Version**: 0.2.1
> **Status**: Active Development, Production-Ready Core

---

## 📋 Table of Contents

1. [Project Synopsis](#project-synopsis)
2. [Core Architecture](#core-architecture)
3. [What Has Been Done](#what-has-been-done)
4. [Current State](#current-state)
5. [What's Working Well](#whats-working-well)
6. [Known Limitations & Areas for Improvement](#known-limitations--areas-for-improvement)
7. [What's Next](#whats-next)
8. [Quick Start for Contributors](#quick-start-for-contributors)
9. [Key Resources](#key-resources)

---

## Project Synopsis

**Atropos** is Nous Research's microservice framework for asynchronous Reinforcement Learning (RL) with Large Language Models (LLMs). Named after the Greek fate who cuts the thread of life, Atropos guides language models toward their optimal potential through reinforcement learning.

### Core Purpose

Atropos addresses the fundamental challenge of training LLMs through interactive, multi-turn reinforcement learning by:

1. **Decoupling inference from training**: Environments run as independent microservices, generating rollout data asynchronously
2. **Enabling scalability**: Multiple environment instances can contribute to a central training pipeline
3. **Supporting diversity**: Different environment types can train models on heterogeneous tasks simultaneously
4. **Standardizing interfaces**: Trainer-agnostic and inference-agnostic design allows easy experimentation

### Design Philosophy

Unlike traditional RL frameworks (e.g., Gymnasium's MDP-based approach), Atropos treats environments as **dataloaders** rather than state machines:

- **Inference-scoring fusion**: Both generation and reward computation happen within environments
- **Groups as atomic units**: Data is organized in groups (for algorithms like GRPO, DPO) rather than individual trajectories
- **Token-level control**: Environments handle tokenization, enabling token-level rewards and mixing chat/completion-based tasks
- **Async-first**: Built for asynchronous, distributed RL from the ground up

---

## Core Architecture

### System Components

```
┌─────────────────────────────────────────────────────────────┐
│                      Training Pipeline                       │
│  ┌──────────────┐      ┌──────────────┐      ┌───────────┐ │
│  │   Trainer    │◄─────┤  Atropos API │◄─────┤ Env 1-N   │ │
│  │ (GRPO/PPO/   │      │   Server     │      │(Micro-    │ │
│  │  etc.)       │──────►│ (FastAPI)    │      │ services) │ │
│  └──────────────┘      └──────────────┘      └───────────┘ │
│         │                      │                     │       │
│         │                      │                     │       │
│    ┌────▼─────┐          ┌────▼─────┐         ┌─────▼─────┐│
│    │  Model   │          │Trajectory│         │ Inference │││
│    │ Weights  │          │  Storage │         │  Servers  │││
│    │          │          │          │         │(vLLM/     │││
│    └──────────┘          └──────────┘         │ SGLang)   │││
│                                                └───────────┘│
└─────────────────────────────────────────────────────────────┘
```

### Key Directories

| Directory | Purpose | Lines of Code |
|-----------|---------|---------------|
| `atroposlib/` | Core library with base classes and utilities | ~4,825 |
| `atroposlib/envs/` | Base environment class and server handling | Core abstractions |
| `atroposlib/api/` | FastAPI server for trajectory collection | Central hub |
| `atroposlib/cli/` | CLI tools (run-api, view-run, data generation) | User tools |
| `environments/` | Production-ready RL environments | 15+ environments |
| `environments/community/` | Community-contributed environments | 9+ environments |
| `example_trainer/` | Reference GRPO trainer implementation | Example only |

### Core Classes

1. **BaseEnv** (`atroposlib/envs/base.py`)
   - Abstract base for all environments
   - Handles trajectory collection, scoring, server interaction
   - Built-in WandB logging, checkpointing, worker management
   - Required methods: `setup()`, `get_next_item()`, `collect_trajectory()`, `evaluate()`

2. **ServerManager** (`atroposlib/envs/server_handling/server_manager.py`)
   - Manages inference server discovery and load balancing
   - Supports local, Slurm, and manual server configurations
   - Handles request queuing and retry logic

3. **APIServer** (`atroposlib/api/server.py`)
   - Central FastAPI server (`run-api`)
   - Coordinates between environments and trainers
   - Manages trajectory storage and batch distribution

### Data Flow

1. **Environment** generates prompts via `get_next_item()`
2. **ServerManager** sends prompts to inference servers (OpenAI-compatible APIs)
3. **Environment** scores responses in `collect_trajectory()` or `collect_trajectories()`
4. **Grouped rollouts** (ScoredDataGroup) sent to API server
5. **Trainer** fetches batches from API server
6. **Model weights** updated, inference servers refreshed

---

## What Has Been Done

### Core Framework (Established ~April 2025)

- ✅ **Async microservice architecture** with FastAPI-based API server
- ✅ **BaseEnv abstraction** supporting multi-turn, multi-agent RL
- ✅ **ServerManager** with Slurm auto-discovery and local server support
- ✅ **CLI tools**: `run-api`, `view-run`, `atropos-sft-gen`, `atropos-dpo-gen`
- ✅ **WandB integration** with automatic rollout logging and visualization
- ✅ **Checkpointing system** for long-running training jobs
- ✅ **Token-level control** with environment-managed tokenization

### Production Environments (15+)

**Mathematical Reasoning:**
- GSM8K (multiple variants)
- MATH (competition math)
- Math QA datasets
- Math Server Zero (DeepMath-103K)

**Language Understanding:**
- MCQA Thinking (MMLU with chain-of-thought)
- Instruction Following (RLVR-IFeval)

**Specialized Tasks:**
- Tool Calling (Berkeley Function Calling Benchmark: 4.6x improvement)
- Financial Fundamentals Prediction (2.5x accuracy improvement)
- RLAIF Server (personality training - Egregore, Ascension Maze models)
- Code Execution (MBPP, HumanEval)

**Game Environments:**
- Blackjack (standard + thinking variants)
- Taxi (Gymnasium)

**Multimodal:**
- OCR VQA
- Pixmo (clocks, counting, point explanations)
- CLEVR (visual reasoning)

### Community Contributions (May 2025 Integration Push)

Recent major integration of 9 community environments:

1. **Lean Proof Environment** (@GabinFay) - Formal theorem proving with Lean 4
2. **Router Environment** (@GabinFay) - Multi-agent coordination with MCP tools
3. **Philosophical RLAIF** (@GabinFay) - Deep philosophical reasoning training
4. **Playwright Agent** (@erikqu) - Web automation with browser control
5. **Metric Card Generator** (@vivek100) - Structured JSON generation
6. **UFC Prediction** (@edmundman) - Fight prediction with TTS commentary
7. **Accessibility Auto-Fixer** (@joshgarza) - WCAG compliance remediation
8. **ExamCraft** (@RoshanSanjeev) - Adaptive AI teacher training
9. **Cat Behavior Communication** (@krishpop) - Non-verbal animal communication

### Training Infrastructure

- ✅ **Example GRPO trainer** with vLLM integration
- ✅ **Axolotl plugin** for production training workflows
- ✅ **Dataset environment** for flexible HuggingFace dataset integration
- ✅ **Offline data generation** tools for SFT/DPO workflows

### Published Results

**Tool Calling Specialist:**
- Parallel tasks: 10% → 46% (4.6x improvement)
- Simple tasks: 21% → 51.75% (2.5x improvement)
- Model: DeepHermes-ToolCalling-Specialist-Atropos

**Financial Prediction Specialist:**
- Directional accuracy: 20% → 50% (2.5x improvement)
- Model: DeepHermes-Financial-Fundamentals-Prediction-Specialist-Atropos

**RLAIF Personality Models:**
- DeepHermes Egregore v1/v2
- DeepHermes Ascension Maze

### Recent Development Activity (May 2025)

Major focus on community integration and code quality:

- 117 commits integrating 9 community environments
- Comprehensive linting and formatting standardization (black, flake8, isort)
- Pre-commit hooks setup for code quality
- Asyncio event loop handling fixes
- CLI argument default factory improvements
- Community environment documentation standardization

---

## Current State

### Production Readiness

**Core Framework**: ✅ Production Ready
- Stable API contracts
- Well-tested base classes
- Comprehensive documentation
- Active usage in published research

**Trainer Integration**: ⚠️ Reference Implementation
- Example trainer is for demonstration only
- Axolotl plugin recommended for production
- Community can integrate with custom trainers

**Community Environments**: 🔄 Validation Pending
- Code reviewed and integrated
- Not yet rigorously tested on compute clusters
- Documentation complete

### Active Development Areas

1. **Community Growth**: Accepting and integrating new environment contributions
2. **Code Quality**: Standardizing linting, formatting, pre-commit hooks
3. **Documentation**: Expanding guides, FAQs, and examples
4. **Bug Fixes**: Addressing edge cases in async handling and CLI args

### Upcoming Milestone

**Atropos Hackathon** - San Francisco, May 18, 2025
- In-person event for LLM RL environment development
- Focus on building and experimenting with new environments

---

## What's Working Well

### ✅ Strengths

1. **Async Architecture**
   - Clean separation of inference and training
   - Scales effortlessly (just launch more environment instances)
   - Multiple environments can contribute to single training run

2. **Flexibility**
   - Inference-agnostic: Works with any OpenAI-compatible API
   - Trainer-agnostic: Example trainer + Axolotl plugin + custom trainers
   - Environment diversity: Single-turn to complex multi-agent scenarios

3. **Developer Experience**
   - BaseEnv abstraction is intuitive
   - Rich CLI tools for debugging (`process`, `view-run`)
   - Excellent documentation (README, FAQ, base class docs)
   - WandB integration makes debugging visual and easy

4. **Research Impact**
   - Published models showing significant improvements
   - Growing community of contributors
   - Real-world validation of approach

5. **Data Pipeline**
   - Offline data generation (`atropos-sft-gen`, `atropos-dpo-gen`) bridges RL and SFT/DPO
   - Group-based data structure supports modern algorithms (GRPO, DPO)
   - Token-level rewards enable fine-grained control

### 📊 Proven Results

- 4.6x improvement on tool calling (parallel tasks)
- 2.5x improvement on financial prediction
- Multiple published model artifacts on HuggingFace
- Active community creating diverse environments

---

## Known Limitations & Areas for Improvement

### Current Limitations

1. **Example Trainer**
   - Not optimized for production use
   - No multimodal support in example trainer
   - Recommended to use Axolotl plugin instead

2. **Multimodal Support**
   - Core framework supports multimodal (message lists)
   - Example trainer does not
   - Community should use production trainers (Axolotl) for multimodal

3. **Community Environment Validation**
   - Recent contributions not yet cluster-tested
   - May have bugs or performance issues
   - Use with caution in production

4. **Documentation Gaps**
   - Some advanced features under-documented
   - Slurm setup could use more examples
   - Multimodal environment guide needed

5. **Testing Coverage**
   - Limited automated testing
   - Relies heavily on manual validation
   - Pre-commit hooks recently added but not comprehensive

### Known Issues

- Asyncio event loop handling edge cases (recently fixed)
- CLI argument default factory issues (recently fixed)
- Some community environments may need refinement (marked in docs)

---

## What's Next

### Immediate Priorities (Next 1-3 Months)

1. **Community Environment Validation**
   - Test all 9 recent community contributions on cluster
   - Identify and fix any bugs or performance issues
   - Document best practices learned

2. **Hackathon Preparation (May 18, 2025)**
   - Create starter templates for environment development
   - Prepare tutorials and workshops
   - Set up infrastructure for participants

3. **Documentation Expansion**
   - Advanced Slurm setup examples
   - Multimodal environment development guide
   - Video tutorials for common workflows
   - Troubleshooting guide

4. **Code Quality**
   - Expand test coverage
   - Add integration tests for environments
   - Improve pre-commit hooks
   - Static type checking expansion

### Medium-Term Goals (3-6 Months)

1. **Trainer Ecosystem**
   - Support more production trainers beyond Axolotl
   - Reference implementations for PPO, other algorithms
   - Better trainer documentation and comparison

2. **Performance Optimization**
   - Profile and optimize hot paths
   - Reduce memory overhead
   - Faster trajectory serialization

3. **Environment Library Growth**
   - More domain-specific environments (biology, chemistry, etc.)
   - Multi-modal game environments
   - Real-world API integration environments

4. **Developer Tools**
   - Better visualization tools
   - Improved debugging capabilities
   - Environment testing framework
   - Performance profiling tools

### Long-Term Vision (6+ Months)

1. **Enterprise Features**
   - Enhanced security and auth
   - Multi-tenancy support
   - Advanced monitoring and observability

2. **Research Directions**
   - Process reward models
   - Curriculum learning support
   - Multi-agent coordination primitives

3. **Platform Expansion**
   - Cloud deployment guides (AWS, GCP, Azure)
   - Kubernetes support
   - Managed service considerations

### Community Wishlist

Based on current trajectory, community likely wants:

- More example environments across domains
- Better multimodal support in example trainer
- Production deployment guides
- Performance benchmarking suite
- Environment template generator

---

## Quick Start for Contributors

### For Environment Developers

1. **Setup**
   ```bash
   git clone https://github.com/NousResearch/atropos.git
   cd atropos
   pip install -e ".[dev]"
   pre-commit install
   ```

2. **Create Environment in `environments/community/`**
   - Subclass `BaseEnv`
   - Implement required methods: `setup()`, `get_next_item()`, `collect_trajectory()`, `evaluate()`
   - Add documentation and requirements

3. **Test Locally**
   ```bash
   # Test inference without API server
   python environments/community/my_env.py process --env.data_path_to_save_groups test.jsonl

   # Or test with full pipeline
   run-api &
   python environments/community/my_env.py serve --slurm False
   view-run  # In another terminal
   ```

4. **Submit PR**
   - Follow PR template
   - Include README with setup instructions
   - Demonstrate it works locally

### For Core Contributors

1. **Key Files**
   - `atroposlib/envs/base.py` - Core environment abstraction
   - `atroposlib/envs/server_handling/server_manager.py` - Inference management
   - `atroposlib/api/server.py` - Central API server

2. **Development Standards**
   - Run `pre-commit run --all-files` before committing
   - Add tests for new features
   - Update documentation
   - Follow existing patterns

3. **Testing**
   ```bash
   pytest  # Run test suite
   python environments/gsm8k_server.py serve --slurm False  # Integration test
   ```

### For Researchers

1. **Use Existing Environments**
   - Start with GSM8K or MCQA for simple tasks
   - Try tool_calling for function calling
   - Explore community environments for specialized tasks

2. **Generate Offline Datasets**
   ```bash
   run-api &
   python environments/gsm8k_server.py serve --slurm False
   atropos-sft-gen output.jsonl --tokenizer Qwen/Qwen2.5-1.5B-Instruct
   ```

3. **Run Training**
   - Use Axolotl plugin for production
   - Use example trainer for quick experiments
   - Monitor with WandB

---

## Key Resources

### Documentation

| Resource | Location | Purpose |
|----------|----------|---------|
| Main README | `/README.md` | Project overview and quick start |
| BaseEnv Docs | `/atroposlib/envs/README.md` | Environment development guide |
| Config Guide | `/CONFIG.md` | Configuration options |
| FAQ | `/atroposlib/FAQ.md` | Common questions (especially for SFT/DPO users) |
| Contributing | `/CONTRIBUTING.md` | Contribution guidelines |
| Environments Overview | `/environments/README.md` | All available environments |
| Community Envs | `/environments/community/README.md` | Community contributions |
| Slurm Guide | `/SLURM.md` | Distributed training setup |
| API Docs | `/atroposlib/api/README.md` | API server documentation |

### Code Examples

- **Example Trainer**: `example_trainer/grpo.py` - Reference GRPO implementation
- **Simple Environment**: `environments/gsm8k_server.py` - Mathematical reasoning
- **Complex Environment**: `environments/tool_calling_server.py` - Function calling
- **Multimodal**: `environments/multimodal_dpo/` - Vision + language
- **Game**: `environments/game_environments/gymnasium/blackjack/` - Interactive RL

### External Resources

- **Axolotl Plugin**: https://github.com/axolotl-ai-cloud/plugin-atropos
- **HuggingFace Models**: https://huggingface.co/NousResearch
- **Twitter**: https://x.com/NousResearch
- **Website**: https://nousresearch.com

### CLI Tools Reference

```bash
# Start API server (required for most workflows)
run-api

# View rollouts in browser
view-run
view-run-multimodal  # For multimodal data

# Generate offline training data
atropos-sft-gen output.jsonl --tokenizer MODEL_NAME
atropos-dpo-gen output.jsonl --tokenizer MODEL_NAME

# Run environment in inference-only mode
python environments/ENV_NAME.py process --env.data_path_to_save_groups output.jsonl

# Serve environment as microservice
python environments/ENV_NAME.py serve --slurm False
python environments/ENV_NAME.py serve --config config.yaml

# Monitor inference nodes (for Slurm)
inference-node-wandb-watcher --api_addr http://localhost:8000 --tp 1 --node_num 0
```

### Project Stats (as of November 2025)

- **Version**: 0.2.1
- **Python**: 3.10+
- **License**: MIT
- **Core Library**: ~4,825 lines of code
- **Production Environments**: 15+
- **Community Environments**: 9+
- **Published Models**: 5+
- **Contributors**: 15+ (including community)
- **Recent Activity**: Very Active (117+ commits in May 2025)

---

## Summary for AI Assistants

When helping users with Atropos:

1. **For beginners**: Start with FAQ, README, and simple environments (GSM8K)
2. **For environment developers**: Point to BaseEnv docs and community contribution guide
3. **For researchers**: Emphasize offline data generation and Axolotl integration
4. **For production**: Recommend Axolotl plugin over example trainer
5. **For debugging**: Use `process` subcommand and `view-run` tool
6. **For distributed**: Reference SLURM.md for multi-node setup

**Common Pitfalls**:
- Example trainer is not production-ready (use Axolotl)
- Must run `run-api` before environments can send data
- Community environments not yet fully validated
- SLURM setup requires careful environment variable configuration

**Project Philosophy**:
- Async-first, microservice architecture
- Flexibility over prescriptiveness
- Token-level control
- Group-based data structure
- Inference and trainer agnostic

The project is in active development with a strong community, proven research results, and a clear roadmap. The May 2025 hackathon indicates strong momentum and community engagement.
