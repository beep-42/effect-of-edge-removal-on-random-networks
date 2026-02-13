#!/usr/bin/env python3

"""
The simulation logic for analysis of modifications on random network graphs with traversing agents.
"""

__author__ = "Jakub Telcer"
__license__ = "GPL"
__version__ = "1.0.0"
__maintainer__ = "Jakub Telcer"
__status__ = "Development"

from net import RoadNetwork
import numpy as np
from agent import Agent


class Simulation:

    def __init__(self, network: RoadNetwork,
                  max_timesteps: int, show=False):
        
        self.network = network
        self.max_timesteps = max_timesteps
        self.t = 0
        self.show = show
        self.finish_times = []

    def step(self):
        """Advance the simulation by one timestep."""
        # 1. Calculate shortest paths for all agents based on current traffic conditions

        if self.t >= self.max_timesteps:
            raise StopIteration("Maximum number of timesteps reached.")

        total_agents = 0

        while True:

            change = False
            paths = self.network.calculate_shortest_path()

            for edge in self.network.g.edges:
                total_agents += len(self.network.edge_agents[self.network.edge_index[edge]])

                if len(self.network.edge_agents[self.network.edge_index[edge]]) > 0 \
                and self.network.edge_agents[self.network.edge_index[edge]][0].arrival_time is not None \
                and self.network.edge_agents[self.network.edge_index[edge]][0].arrival_time <= self.t:
                    
                    agent = self.network.edge_agents[self.network.edge_index[edge]].popleft()  # get the first agent in the queue
                    current = agent.next

                    if current == agent.target:
                        self.finish_times.append(self.t)
                        continue  # agent has reached its target, do not redeploy

                    if current < agent.target:
                        agent.next = paths[current][agent.target][1]
                    else:
                        agent.next = paths[agent.target][current][-2]

                    agent.arrival_time = None # reset arrival time for the next edge
                    self.network.deploy_agent(tuple(sorted([current, agent.next])), agent)  # deploy the agent to the next edge

                    change = True

            if not change:
                break

        if total_agents == 0:
            raise StopIteration("No more agents in transit.")


        # 2. Update the arrival time of all agents on the edges based on the current traffic conditions
        for edge in self.network.g.edges:
            travel_time = self.network.get_travel_time_on_edge(edge)
            self.network.update_all_new_agent_arrival(edge, self.t + travel_time)

        # 3. Increment time
        self.t += 1

    def running(self) -> bool:
        """Check if the simulation is still running."""
        return self.t < self.max_timesteps and any(len(q) > 0 for q in self.network.edge_agents)
    
    def get_n_of_agents_in_transit(self) -> int:
        """Return the total number of agents currently in transit."""
        return sum(len(q) for q in self.network.edge_agents)

    def show(self):
        """Visualise the current state of the simulation."""
        pass

    def deploy_agents(self):
        """Deploy agents on the network for t=0. Deploy agents one by one parallely from every source node. Every agent in queue is influenced by agents deployed before but 
        not by agents that were in any queue further or at the same position as the agent."""
        
        source_counts = self.network.directions.sum(axis=1)
        target_counts = np.copy(self.network.directions)
                    

        while np.sum(source_counts) > 0:
            # calculate paths, deploy one agent from every source node, update paths and calculate travel time for deployed agents, deploy next agent, etc. until all agents are deployed
            paths = dict(self.network.calculate_shortest_path())

            
            # from every source deploy one agent
            for source in range(self.network.g.number_of_nodes()):
        
                if source_counts[source] > 0:
                    # deploy one agent from source

                    target = int(np.random.choice(np.arange(self.network.g.number_of_nodes()), p=target_counts[source]/target_counts[source].sum()))
                    target_counts[source, target] -= 1
                    source_counts[source] -= 1

                    try:
                        if source != target:
                            if source < target:

                                next = paths[source][target][1]
                                self.network.deploy_agent(tuple(sorted([source, next])), Agent(source, target, next))

                            else:
                                next = paths[target][source][-2]
                                self.network.deploy_agent((next, source), Agent(source, target, next))
                    except KeyError:
                        pass
                        # print(f"Skipping agent from {source} to {target}.")

            for edge in self.network.g.edges:
                travel_time = self.network.get_travel_time_on_edge(edge)
                self.network.update_all_new_agent_arrival(edge, travel_time) 

             