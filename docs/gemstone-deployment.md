# Deploying YOLOX-S-Lite to T3 Gemstone O1 (AM67A / TIDL-C7x)

This guide records the transfer and camera-pipeline prototype for the package named road_damage_yolox_s_lite_v2_3class. It documents the commands and observed limits; it is not a validated flight deployment.

## Observed status

| Check | Observed result |
| --- | --- |
| Package transfer and extraction | Confirmed on the board |
| EdgeAI environment and ONNX Runtime providers | Confirmed; TIDL providers were listed |
| IMX219 CSI capture through TI ISP | Confirmed with a finite-frame pipeline |
| Camera-only QGroundControl preview | Confirmed |
| Camera plus model pipeline | Attempted; boxes were unreliable and class names appeared as undefined |
| Detection accuracy, end-to-end latency, FPS, CPU load, and accelerator utilization | Not measured |

Provider availability and a generated tidlinferer pipeline do not prove that the model is correctly executing on the accelerator. The integrated model output is not validated and must not be treated as flight-ready.

## Target and package

The observed board environment was Ubuntu 22.04.5, T3 Gemstone O1 (AM67A/J722S), with EdgeAI SDK 11_00_00. The reported packages were:

| Package | Reported version |
| --- | --- |
| t3-gem-o1-edgeai | 11.0-3~ubuntu22.04 |
| arm-tidl-j722s | 11.0.0-2~ubuntu22.04 |
| t3-edgeai-firmware | 11.0.1 |
| t3-onnxruntime | 1.15.0-3~ubuntu22.04 |

The transferred archive was road_damage_yolox_s_lite_v2_3class_deploy_11_00_06.tar.gz. It contained the ONNX graph and prototxt, TIDL compiled subgraph and I/O artifacts, param.yaml, and dataset.yaml. Do not transfer only the ONNX file: the EdgeAI application expects the model metadata and compiled artifacts alongside it.

The package suffix indicates TIDL tools 11_00_06, while the board reported SDK 11_00_00. A firmware-version value in param.yaml does not establish compatibility. Use a compiler/tool package matched to the board SDK and validate the resulting inference before relying on it.

## Transfer from Windows/WSL

In WSL, confirm the archive exists and obtain its Windows path:

~~~bash
test -f "$HOME/road_damage_yolox_s_lite_v2_3class_deploy_11_00_06.tar.gz" && \
  wslpath -w "$HOME/road_damage_yolox_s_lite_v2_3class_deploy_11_00_06.tar.gz"
~~~

In Windows PowerShell, use the path printed above:

~~~powershell
scp "\\wsl.localhost\Ubuntu\home\<WSL_USER>\road_damage_yolox_s_lite_v2_3class_deploy_11_00_06.tar.gz" gemstone@<GEMSTONE_IP>:/home/gemstone/
~~~

Replace WSL_USER and GEMSTONE_IP with the values on the machine. The successful transfer in this setup was about 37 MB.

## Extract and verify on Gemstone

Run these commands in the Gemstone shell. Root access was used for the EdgeAI environment and camera pipeline:

~~~bash
sudo -i
source /opt/t3-edgeai-env

mkdir -p /home/gemstone/road_damage_yolox_s_lite_v2_3class_11_00_06
tar -xzf /home/gemstone/road_damage_yolox_s_lite_v2_3class_deploy_11_00_06.tar.gz \
  -C /home/gemstone/road_damage_yolox_s_lite_v2_3class_11_00_06 \
  --strip-components=1

find /home/gemstone/road_damage_yolox_s_lite_v2_3class_11_00_06 \
  -maxdepth 2 -type f -printf '%P\t%s bytes\n' | sort
~~~

The model directory used by the pipeline is:

~~~text
/home/gemstone/road_damage_yolox_s_lite_v2_3class_11_00_06
~~~

Check the installed runtime and providers in the same shell:

~~~bash
source /opt/t3-edgeai-env
python3 -c "import onnxruntime as ort; print(ort.get_available_providers())"
~~~

The observed provider list included TIDLExecutionProvider, TIDLCompilationProvider, and CPUExecutionProvider. This only confirms that the providers are installed.

## Generate and run the camera/model pipeline

The camera used was IMX219 on CSI. gem-camera-setup reported:

- Capture device: /dev/video-imx219-cam0
- Sensor subdevice: /dev/v4l-imx219-subdev0
- Bayer format: SRGGB8_1X8, 1920 × 1080
- ISP required: yes

The board-side OptiFlow configuration used those camera values, the model directory above, a visualization threshold of 0.3, and a remote H.264 output to the receiving computer on UDP port 5600. Set the receiving computer's current Wi-Fi IP; do not reuse an old DHCP address.

With the EdgeAI environment loaded, generate the pipeline first:

~~~bash
export SOC=j722s
/opt/edgeai-gst-apps/optiflow/optiflow.py /home/gemstone/road_damage_qgc.yaml -t
~~~

The generated pipeline should show the CSI source and tiovxisp, model preprocessing, tidlinferer, tidlpostproc, and the configured video output. The -t option prints the pipeline; it does not start the live stream. Remove -t to run the configured pipeline after checking the generated command and receiver settings.

For a camera-only baseline, the following ISP-to-H.264/RTP path was used to send the camera image to QGroundControl. It does not run the damage model:

~~~bash
gst-launch-1.0 -e -v \
  v4l2src device=/dev/video-imx219-cam0 io-mode=5 ! queue leaky=2 ! \
  video/x-bayer,width=1920,height=1080,framerate=30/1,format=rggb ! \
  tiovxisp sensor-name=SENSOR_SONY_IMX219_RPI \
    dcc-isp-file=/opt/imaging/imx219/linear/dcc_viss.bin format-msb=7 \
    sink_0::dcc-2a-file=/opt/imaging/imx219/linear/dcc_2a.bin \
    sink_0::device=/dev/v4l-imx219-subdev0 ! \
  video/x-raw,format=NV12,width=1920,height=1080 ! \
  v4l2h264enc extra-controls="controls, frame_level_rate_control_enable=1, video_bitrate=2000000, video_gop_size=30" ! \
  h264parse ! rtph264pay config-interval=1 pt=96 ! \
  udpsink host=<RECEIVER_IP> port=5600 sync=false
~~~

Configure QGroundControl to receive UDP H.264 on port 5600 and allow inbound UDP traffic on that port in Windows Firewall. The camera-only path confirmed video reception; the model-integrated path did not produce validated detections.

## Troubleshooting

| Symptom | Check and action |
| --- | --- |
| SSH/SCP reports timeout, No route to host, or DestinationHostUnreachable | Confirm the board is powered and on the same reachable Wi-Fi network; recheck its current IP and port 22. These messages indicate a network path problem, not a model or archive problem. |
| SCP says stat local ... No such file | Check the archive path in WSL with test -f; use wslpath -w and pass its result to Windows scp. Use scp for network copying, not cp. |
| /dev/video-imx219-cam0 is missing | Run gem-camera-setup, verify the CSI camera overlay and sensor subdevice, then inspect the listed device symlinks. The device name can change if the camera/overlay changes. |
| V4L2 returns VIDIOC_STREAMON ... Broken pipe | Inspect the media graph with media-ctl -p and confirm the CSI receiver pad format matches the sensor's 1920 × 1080 RGGB output. Test the camera through tiovxisp; raw Bayer data alone is not a display-ready color image. |
| GStreamer returns not-negotiated (-4) | Check the caps at each pipeline boundary. First verify the known ISP-to-fakesink path, then add scaler, encoder, and network output one stage at a time. A fakesink test proves frames reach that sink; it does not display or transmit them. |
| tiovxisp initialization reports /dev/mem or global timer errors | The inspection was run without the board's required hardware privileges. Load /opt/t3-edgeai-env in the same privileged shell used for the camera pipeline. Do not treat a failed unprivileged plugin inspection as proof the sensor is faulty. |
| VLC/QGC opens but shows a blank image | Check sender destination IP, UDP port, H.264/RTP settings, receiver mode, and Windows inbound firewall rule. A camera-only ISP/H.264 stream is a useful baseline before adding inference. |
| no element v4l2jpegenc | That plugin was not present on the board. Use the available H.264 encoder path for the tested QGroundControl preview; do not assume the JPEG encoder exists. |
| OptiFlow warns that SOC is missing | In the same shell, source the EdgeAI environment and set export SOC=j722s before generating the pipeline. |
| TIDL_TOOLS_PATH is empty | Confirm the EdgeAI environment was sourced in the same shell and inspect the variable with printenv TIDL_TOOLS_PATH. Do not guess a tools path or firmware value. |
| TIDL reports Graph verify failed, target callbacks ... failed, or Create state function failed | Compare the host compiler/TIDL tools release, board SDK, firmware, ONNX graph, prototxt, and compiled artifacts. Here the package was built with a 11_00_06 tool suffix while the board reported SDK 11_00_00; compatibility remains unverified. Rebuild with a matching supported toolchain, then rerun inference. |
| The overlay displays undefined class names or boxes on irrelevant regions | Check the model's three class IDs/order against prototxt, dataset.yaml, exported model outputs, and param.yaml label mapping. A manual label-map edit was attempted but did not validate the output. Do not copy a guessed mapping; verify predictions on labeled images and regenerate the export/package if metadata is inconsistent. Bad boxes can also indicate model quality or preprocessing mismatch, not only a display-name issue. |
| kmsprint is missing from init_script.sh | This indicates a missing display utility in that script path. It did not prevent the camera/ISP pipeline from being tested; verify capture and the chosen receiver independently. |

## Validation still required

Before treating this as a working deployment:

1. Rebuild TIDL artifacts with a toolchain version supported by the board's exact EdgeAI SDK.
2. Resolve class-index mapping and verify all three labels on known, labeled inputs.
3. Measure accelerator latency, total camera-to-result latency, frame rate, CPU use, and memory on the actual board.
4. Evaluate representative IMX219/drone footage and report detection metrics separately from the camera-stream test.
5. Test the complete system with ArduPilot and flight hardware only after bench validation.

No CPU/accelerator percentage split was measured. OptiFlow assigns the inference stage through its TIDL pipeline element; camera acquisition, ISP, video transport, and other stages are separate parts of the system pipeline. A generated pipeline or listed execution provider is not a utilization measurement.

