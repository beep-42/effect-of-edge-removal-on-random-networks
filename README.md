
# Simulated Road Network: Edge Removal Impact Analysis
Overview written by copylot, see the paper for human generated text ;)
## Overview

This project investigates the hypothesis that removing an edge from a graph can have **equivalent effects on traversal times** for multiple agents navigating the network. Rather than adding edges, this simulation removes them to study the impact on agent transit times across a road network.

## Project Concept

The core idea is inspired by network theory: in densely connected graphs, removing a single edge may not always increase travel times proportionally. In some cases, it can actually improve efficiency by:
- Redistributing traffic across alternative routes
- Reducing congestion on the removed edge's former path

This project tests this hypothesis through agent-based simulation on randomly generated road networks.

## Key Features

- **Random Network Generation**: Creates Watts-Strogatz small-world graphs with configurable parameters
- **Traffic Simulation**: Agents traverse edges with capacity-dependent travel times
- **Comparative Analysis**: Runs parallel simulations with and without edge removal
- **Visualization**: Real-time UI and GIF export of simulations
- **Statistical Analysis**: Collects finish times and agent transit metrics

## Project Structure

```
├── net.py              # Network graph generation and management
├── agent.py            # Agent class definition
├── simulation.py       # Simulation loop logic
├── main.py             # Entry points and visualization
├── settings.py         # Configuration parameters
├── analysis.ipynb      # Statistical analysis notebook
└── README.md           # This file
```

## Usage

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```


### Basic Commands

```bash
# Single simulation with interactive UI
python3 main.py single-ui

# Side-by-side comparison (baseline vs edge removal)
python3 main.py sidebyside-ui

# Display a random road network graph (no simulation)
python3 main.py show-graph

# Run batch experiments (default: 10 simulations)
python3 main.py batch

# Run batch with custom number of simulations
python3 main.py batch --num 100

# Save batch results to custom file
python3 main.py batch --num 50 --output my_results.json

# Export single simulation as animated GIF
python3 main.py single-gif

# Export side-by-side comparison as animated GIF
python3 main.py sidebyside-gif

# Specify custom GIF output filename
python3 main.py sidebyside-gif --gif-output my_animation.gif

# Display graph with custom number of nodes
python3 main.py show-graph --nodes 20
```

### GPU Acceleration with CUDA

To enable GPU acceleration using **NVIDIA cuGraph** for faster graph operations:

```bash
# Set environment variable and run any command
NX_CUGRAPH_AUTOCONFIG=True python3 main.py batch --num 100
```

**Requirements for GPU acceleration:**
- NVIDIA GPU with CUDA support
- RAPIDS suite installed (`pip install rapids-ai-runtime`)
- NetworkX will automatically use cuGraph for graph operations when available

**Without CUDA acceleration**, the simulation will run on CPU using standard NetworkX operations.

## Visualizations

### Single Simulation
A single simulation showing agents traversing the road network over time with traffic-dependent travel times.

![Single Simulation](figures/simulation_single.gif)

### Side-by-Side Comparison
Comparison of baseline network (left) versus network with removed edge (right). This visualization helps analyze how edge removal affects agent traversal and traffic flow patterns.

![Side-by-Side Comparison](figures/simulation_sidebyside.gif)

## Implementation Details

### Travel Time Model

Travel time on an edge increases linearly with congestion:
```
travel_time = length × (1 + (traffic - capacity) / (capacity + 1))
```

But always takes at least length.

### Agent Behavior

- Agents use shortest-path routing (Bellman-Ford) based on current traffic
- All agents make routing decisions simultaneously each timestep but respect the order at a given road (and can see where the previous agents went and what effect it has on the traffic still at the same timestep t - this behavior is reasonable for fluids, road networks etc.)
- Arrival times and optimal routes are recalculated based on live traffic conditions
