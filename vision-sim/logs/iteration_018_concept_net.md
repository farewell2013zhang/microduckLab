# Iteration 018: two layer concept network

Trained on HF Jobs, l4x1, 30 epochs, 8 minutes of training, job 6ae7be0e0e0338d1bb7da86e, about
$0.13. 24000 samples from 2400 clips with random floors, 6000 for validation. 15751 parameters.
Layers: surface (background, moving object, floor, still object, robot), over it (shade, reflection).
Model in models/concepts_v1/best.pt and in the private dataset repo.

Last epoch: background 0.99, moving object 0.66, floor 0.87, still object 0.72, robot 0, shade 0.21,
reflection 0.44, moving object found 93%, false alarm on empty scenes 24%.
A first job was submitted before the data had uploaded, because the upload's end was not checked.
Cancelled within 2 minutes.
