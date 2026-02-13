#!/usr/bin/env python3

"""
The main file for analysis of modifications on random network graphs with traversing agents.

Run this script with:

NX_CUGRAPH_AUTOCONFIG=True
python3 main.py

To enable GPU acceleration with cuGraph, make sure you have the RAPIDS suite installed and properly configured.
The environment variable `NX_CUGRAPH_AUTOCONFIG=True` will allow NetworkX to automatically use cuGraph for graph operations if a compatible GPU is available.
"""

__author__ = "Jakub Telcer"
__license__ = "GPL"
__version__ = "1.0.0"
__maintainer__ = "Jakub Telcer"
__status__ = "Development"

"""
Idea:
    - a random world graph
    - nodes connected with roads with a given capacity and length (t)
    - if capacity of road is exceeded, the time increases linearly + overhead management constant
    - the agents (cars) are ordered, at every time point the first one in the queue on every crossrode makes a decision
    - all crossrodes make the decision at the same time
    - each agent has a start and end node assigned

How:
    - generate random world graph with node size - amount of cars ending here
    - assign start nodes randomly? or generate similarly the node's start times
    - at time t_i:
        - calculate VxV shortest paths based on current time estimates for a single car (GPS with real traffic info)
        - for every node with a car not in finish:
            - move the car to the next node/edge on the path (assign arrival time based on current situation of the rode when entering the road)
"""

from copy import deepcopy
import argparse

from tqdm import tqdm
from net import RoadNetwork
from simulation import Simulation
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json


def run_many_simulations(num_simulations=10, target_file = "simulation_results.json", num_nodes=25):
    print(f"Running {num_simulations} simulations on random road networks")
    finish_times_list = []
    stuck_agents = []
    finish_times_list_removed_edge = []
    stuck_agents_removed_edge = []

    for i in tqdm(range(num_simulations)):
        # print(f"Simulation {i+1}/{num_simulations}")
        network1 = RoadNetwork(num_nodes, 5, 0.1, 4, 1, 3, 1)
        network2 = deepcopy(network1)
        network2.remove_random_edge()

        sim = Simulation(network1, max_timesteps=1000)
        sim.deploy_agents()
        while sim.running():
            sim.step()
        finish_times_list.append(sim.finish_times)
        stuck_agents.append(sim.get_n_of_agents_in_transit())

        sim = Simulation(network2, max_timesteps=1000)
        sim.deploy_agents()
        while sim.running():
            sim.step()
        finish_times_list_removed_edge.append(sim.finish_times)
        stuck_agents_removed_edge.append(sim.get_n_of_agents_in_transit())

    # save all the data as json
    with open(target_file, 'w') as f:
        json.dump({
            "finish_times_list": finish_times_list,
            "stuck_agents": stuck_agents,
            "finish_times_list_removed_edge": finish_times_list_removed_edge,
            "stuck_agents_removed_edge": stuck_agents_removed_edge
        }, f)

    # # Plotting the distribution of finish times across all simulations
    # sns.set_style("whitegrid")
    # plt.figure(figsize=(10, 6))
    # for i, finish_times in enumerate(finish_times_list):
    #     sns.histplot(finish_times, bins=20, label=f'Simulation {i+1}', alpha=0.5)
    # plt.xlabel("Finish time")
    # plt.ylabel("Number of agents")
    # plt.title("Distribution of finish times for agents across simulations")
    # plt.legend()
    # plt.show()

def run_single_ui(num_nodes=15):

    print("Test running a simulation on a random road network")
    network = RoadNetwork(num_nodes, 5, 0.1, 4, 1, 3, 1)

    sim = Simulation(network, max_timesteps=1000)
    sim.deploy_agents()

    fig = plt.figure()
    subax1 = plt.subplot(111)

    while sim.running():
        fig.suptitle(f"Time: {sim.t}, Agents in transit: {sum(len(q) for q in sim.network.edge_agents)}")
        sim.step()
        subax1.clear()
        network.draw()
        plt.pause(0.001)


    fig.clear()
    plt.close(fig)
    
    sns.set_style("whitegrid")

    sns.histplot(sim.finish_times, bins=20)
    plt.xlabel("Finish time")
    plt.ylabel("Number of agents")
    plt.title("Distribution of finish times for agents")
    plt.show()

def show_graph(num_nodes=15):
    print(f"Displaying a random road network with {num_nodes} nodes")
    network = RoadNetwork(num_nodes, 5, 0.1, 4, 1, 3, 1)
    
    fig = plt.figure()
    plt.title(f"Road Network ({num_nodes} nodes)")
    network.draw()
    plt.show()

def run_side_by_side_ui(num_nodes=30):
    print("Test running a simulation on a random road network")
    network1 = RoadNetwork(num_nodes, 5, 0.1, 4, 1, 2, 1)
    network2 = deepcopy(network1)
    network2.remove_random_edge()

    # sim = Simulation(network, max_timesteps=1000)
    # sim.deploy_agents()


    # fig = plt.figure()
    # subax1 = plt.subplot(111)

    # while sim.running():
    #     fig.suptitle(f"Time: {sim.t}, Agents in transit: {sum(len(q) for q in sim.network.edge_agents)}")
    #     sim.step()
    #     subax1.clear()
    #     network.draw()
    #     plt.pause(0.001)

    fig = plt.figure()
    ax_left = plt.subplot(121)
    ax_right = plt.subplot(122)

    sim_left = Simulation(network1, max_timesteps=1000)
    sim_left.deploy_agents()
    sim_right = Simulation(network2, max_timesteps=1000)
    sim_right.deploy_agents()
    while sim_left.running() or sim_right.running():
        # Step each simulation if still running
        if sim_left.running():
            sim_left.step()
        if sim_right.running():
            sim_right.step()

        # Update subplot for left sim
        ax_left.clear()
        fig.sca(ax_left)
        network1.draw()
        ax_left.set_title(f"Baseline; t={sim_left.t}\nAgents in transit: {sum(len(q) for q in sim_left.network.edge_agents)}")

        # Update subplot for right sim
        ax_right.clear()
        fig.sca(ax_right)
        network2.draw()
        ax_right.set_title(f"Removed Edge; t={sim_right.t}\nAgents in transit: {sum(len(q) for q in sim_right.network.edge_agents)}")

        # Global suptitle
        fig.suptitle(f"Time: left={sim_left.t}, right={sim_right.t}")

        plt.pause(0.001)  # brief pause to update the display



    fig.clear()
    plt.close(fig)
    
    sns.set_style("whitegrid")

    # sns.histplot(sim.finish_times, bins=20)
    sns.histplot(sim_left.finish_times, cumulative=True, ax=plt.subplot(121))
    sns.histplot(sim_right.finish_times, cumulative=True, ax=plt.subplot(122))
    plt.xlabel("Finish time")
    plt.ylabel("Number of agents")
    plt.title("Distribution of finish times for agents")
    plt.show()

def export_single_gif(output_file="simulation_single.gif", frame_duration=50, num_nodes=15):
    """
    Export a single simulation as an animated GIF.
    
    Args:
        output_file: Output path for the GIF file
        frame_duration: Duration of each frame in milliseconds
        num_nodes: Number of nodes in the road network (default: 15)
    """
    from PIL import Image
    from io import BytesIO
    
    print("Exporting single simulation to GIF...")
    network = RoadNetwork(num_nodes, 5, 0.1, 4, 1, 3, 1)
    
    sim = Simulation(network, max_timesteps=1000)
    sim.deploy_agents()
    
    frames = []
    frame_count = 0
    
    fig = plt.figure(figsize=(8, 8))
    subax1 = plt.subplot(111)
    
    while sim.running():
        fig.suptitle(f"Time: {sim.t}, Agents in transit: {sum(len(q) for q in sim.network.edge_agents)}")
        sim.step()
        subax1.clear()
        network.draw()
        
        # Capture frame to PIL Image
        buf = BytesIO()
        fig.savefig(buf, format='png', dpi=80, bbox_inches='tight')
        buf.seek(0)
        frames.append(Image.open(buf).convert('RGB'))
        frame_count += 1
        
        # Optional: Limit number of frames for performance
        if frame_count % 10 == 0:
            print(f"  Captured {frame_count} frames...")
    
    fig.clear()
    plt.close(fig)
    
    # Save as GIF
    if frames:
        frames[0].save(
            output_file,
            save_all=True,
            append_images=frames[1:],
            duration=frame_duration,
            loop=0
        )
        print(f"Single simulation GIF saved to: {output_file}")
    else:
        print("No frames captured!")

def export_side_by_side_gif(output_file="simulation_sidebyside.gif", frame_duration=50, num_nodes=30):
    """
    Export side-by-side simulations (with and without edge removal) as an animated GIF.
    
    Args:
        output_file: Output path for the GIF file
        frame_duration: Duration of each frame in milliseconds
        num_nodes: Number of nodes in the road network (default: 30)
    """
    from PIL import Image
    from io import BytesIO
    
    print("Exporting side-by-side simulation to GIF...")
    network1 = RoadNetwork(num_nodes, 5, 0.1, 4, 1, 2, 1)
    network2 = deepcopy(network1)
    network2.remove_random_edge()
    
    sim_left = Simulation(network1, max_timesteps=1000)
    sim_left.deploy_agents()
    sim_right = Simulation(network2, max_timesteps=1000)
    sim_right.deploy_agents()
    
    frames = []
    frame_count = 0
    
    fig = plt.figure(figsize=(14, 6))
    ax_left = plt.subplot(121)
    ax_right = plt.subplot(122)
    
    while sim_left.running() or sim_right.running():
        # Step each simulation if still running
        if sim_left.running():
            sim_left.step()
        if sim_right.running():
            sim_right.step()
        
        # Update subplot for left sim
        ax_left.clear()
        fig.sca(ax_left)
        network1.draw()
        ax_left.set_title(f"Baseline; t={sim_left.t}\nAgents in transit: {sum(len(q) for q in sim_left.network.edge_agents)}")
        
        # Update subplot for right sim
        ax_right.clear()
        fig.sca(ax_right)
        network2.draw()
        ax_right.set_title(f"Removed Edge; t={sim_right.t}\nAgents in transit: {sum(len(q) for q in sim_right.network.edge_agents)}")
        
        # Global suptitle
        fig.suptitle(f"Time: left={sim_left.t}, right={sim_right.t}")
        
        # Capture frame to PIL Image
        buf = BytesIO()
        fig.savefig(buf, format='png', dpi=80, bbox_inches='tight')
        buf.seek(0)
        frames.append(Image.open(buf).convert('RGB'))
        frame_count += 1
        
        # Optional: Limit number of frames for performance
        if frame_count % 10 == 0:
            print(f"  Captured {frame_count} frames...")
    
    fig.clear()
    plt.close(fig)
    
    # Save as GIF
    if frames:
        frames[0].save(
            output_file,
            save_all=True,
            append_images=frames[1:],
            duration=frame_duration,
            loop=0
        )
        print(f"Side-by-side simulation GIF saved to: {output_file}")
    else:
        print("No frames captured!")

def main():
    parser = argparse.ArgumentParser(
        description="Road Network Simulation - Analyze the impact of edge removal on agent traversal times",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s single-ui              # Run single simulation with interactive UI
  %(prog)s sidebyside-ui          # Run side-by-side simulations comparing baseline vs edge removal
  %(prog)s show-graph             # Display a random road network graph
  %(prog)s batch --num 50         # Run 50 batch simulations and save results
  %(prog)s single-gif             # Export single simulation as animated GIF
  %(prog)s sidebyside-gif         # Export side-by-side comparison as animated GIF
  
To enable GPU acceleration with NVIDIA cuGraph:
  NX_CUGRAPH_AUTOCONFIG=True %(prog)s <mode>
        """
    )
    
    parser.add_argument(
        'mode',
        choices=['single-ui', 'sidebyside-ui', 'show-graph', 'batch', 'single-gif', 'sidebyside-gif'],
        help="Simulation mode to run"
    )
    
    parser.add_argument(
        '--num', '-n',
        type=int,
        default=10,
        help="Number of simulations to run in batch mode (default: 10)"
    )
    
    parser.add_argument(
        '--output', '-o',
        default='simulation_results.json',
        help="Output file for batch results (default: simulation_results.json)"
    )
    
    parser.add_argument(
        '--gif-output',
        default=None,
        help="Output GIF filename (default: simulation_single.gif or simulation_sidebyside.gif)"
    )
    
    parser.add_argument(
        '--nodes',
        type=int,
        default=None,
        help="Number of nodes in the road network (default: mode-specific)"
    )
    
    args = parser.parse_args()
    
    # Run the selected mode
    if args.mode == 'single-ui':
        run_single_ui(num_nodes=args.nodes or 15)
    elif args.mode == 'sidebyside-ui':
        run_side_by_side_ui(num_nodes=args.nodes or 30)
    elif args.mode == 'show-graph':
        show_graph(num_nodes=args.nodes or 15)
    elif args.mode == 'batch':
        run_many_simulations(num_simulations=args.num, target_file=args.output, num_nodes=args.nodes or 25)
    elif args.mode == 'single-gif':
        output = args.gif_output or 'simulation_single.gif'
        export_single_gif(output_file=output, num_nodes=args.nodes or 15)
    elif args.mode == 'sidebyside-gif':
        output = args.gif_output or 'simulation_sidebyside.gif'
        export_side_by_side_gif(output_file=output, num_nodes=args.nodes or 30)

if __name__ == "__main__":
    main()

