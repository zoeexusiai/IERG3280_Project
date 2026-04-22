## IERG3280 Ride-hailing Dynamic Pricing Simulation

### Run
```sh
pip install -r requirements.txt
python3 main.py
```

What it does
Model city as directed grid graph (NetworkX)
Passenger demand: Poisson per node, time-varying peaks
Pricing:
Fixed price baseline
Surge price based on demand/supply ratio + congestion proxy
Matching: FIFO queue, probabilistic acceptance from D(p)=alpha-beta*p
Rebalancing: idle drivers move toward neighboring higher-price nodes with higher probability
Metrics: revenue, driver utilization, avg passenger waiting time, service rate
Visualization: heatmaps of waiting passengers and surge prices across the grid
