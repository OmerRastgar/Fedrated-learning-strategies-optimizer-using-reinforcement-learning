"""Test MuJoCo IMU sensors with gravity."""
import sys
sys.stdout.reconfigure(line_buffering=True)

import mujoco
import numpy as np

print("1. Testing MuJoCo IMU sensors...", flush=True)

# Model with both accelerometer and framequat (for gyro calculation)
xml = """
<mujoco>
  <option timestep="0.001" gravity="0 0 -9.81"/>
  
  <worldbody>
    <body pos="0 0 0.5">
      <joint type="free"/>
      <geom type="box" size="0.05 0.05 0.02" mass="0.1"/>
      <site name="imu_site" pos="0 0 0"/>
    </body>
  </worldbody>
  
  <sensor>
    <accelerometer name="accel" site="imu_site"/>
    <framequat name="quat" objtype="site" objname="imu_site"/>
  </sensor>
</mujoco>
"""

print("2. Loading model...", flush=True)
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)
print(f"   Model loaded: nq={model.nq}, nv={model.nv}, nsensordata={model.nsensordata}", flush=True)
print(f"   Sensor names: {[model.sensor(i).name for i in range(model.nsensor)]}", flush=True)

print("3. Stepping simulation with motion...", flush=True)
# Apply some forces to create motion
for i in range(100):
    if i < 50:
        # Push in x direction
        data.qfrc_applied[0] = 1.0  # fx
    else:
        # Push in y direction
        data.qfrc_applied[1] = 1.0  # fy
    
    mujoco.mj_step(model, data)
    
    if i % 20 == 0:
        # Read accelerometer (proper acceleration, excluding gravity)
        accel_proper = data.sensordata[0:3].copy()
        
        # Get body orientation quaternion
        quat = data.sensordata[3:7].copy()
        
        # Rotate gravity to body frame and add to get total acceleration
        # In MuJoCo, gravity is in world frame, accelerometer measures proper accel
        # Total accel = proper_accel + gravity_in_body_frame
        rot_mat = np.zeros(9)
        mujoco.mju_quat2Mat(rot_mat, quat)
        rot_mat = rot_mat.reshape(3, 3)
        gravity_world = np.array([0, 0, -9.81])
        gravity_body = rot_mat.T @ gravity_world
        accel_total = accel_proper - gravity_body  # Subtract because MuJoCo uses -g convention
        
        print(f"   Step {i}: time={data.time:.3f}", flush=True)
        print(f"     Proper accel: {accel_proper}", flush=True)
        print(f"     Gravity in body: {gravity_body}", flush=True)
        print(f"     Total accel: {accel_total}", flush=True)

print("4. Done!", flush=True)
