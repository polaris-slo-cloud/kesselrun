import profile

from pympler import tracker

from framework.SimulatorHistory import history, SimulatorHistory
from framework.SimulatorHistoryPlotter import SimulatorHistoryPlotter
from simulations import GoogleProofSimulation, Simulation, BayesianSimulation, RequestPatternSImulationTest



if __name__ == "__main__":
    #Simulation.start_simulation()
    #Simulation.benchmark_simulation()
    #GoogleProofSimulation.start_simulation()  # google example 4, job based price should be 38.544
    #BayesianSimulation.start_bayesian()
    RequestPatternSImulationTest.start_simulation()




