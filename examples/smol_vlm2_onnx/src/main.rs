//! SmolVLM2 vision encoder via ONNX Runtime.
//!
//! Runs the SmolVLM2 vision encoder using ORT instead of Candle, producing image embeddings.
//!
//! # Usage
//!
//! ```text
//! cargo run -p smol_vlm2_onnx -- \
//!   --image-path path/to/image.jpg \
//!   --model-path smolvlm2_vision.onnx \
//!   --ort-dylib-path /path/to/libonnxruntime.so
//! ```

use argh::FromArgs;
use kornia_image::{Image, ImageSize};
use kornia_tensor::{CpuAllocator, Tensor};
use kornia::io::functional as F;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use std::path::PathBuf;
use std::time::Instant;

/// SmolVLM2 input resolution.
const MODEL_IMAGE_SIZE: usize = 384;

/// ImageNet normalization used by the SmolVLM2 image processor.
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

#[derive(FromArgs)]
/// Run the SmolVLM2 vision encoder using ONNX Runtime.
struct Args {
    /// path to the input image
    #[argh(option, short = 'i', long = "image-path")]
    image_path: PathBuf,

    /// path to the vision encoder ONNX model
    #[argh(option, short = 'm', long = "model-path")]
    model_path: PathBuf,

    /// path to the ORT shared library (libonnxruntime.so / onnxruntime.dll)
    #[argh(option, long = "ort-dylib-path")]
    ort_dylib_path: PathBuf,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    env_logger::init();

    let args: Args = argh::from_env();

    std::env::set_var("ORT_DYLIB_PATH", &args.ort_dylib_path);

    let image = F::read_image_any_rgb8(&args.image_path)?;
    log::info!(
        "loaded image {}x{}",
        image.size().width,
        image.size().height
    );

    // `resize_native` operates on f32 images; scale u8 to [0, 1] first, then resize.
    let mut image_f32 = Image::<f32, 3, _>::from_size_val(image.size(), 0.0f32, CpuAllocator)?;
    kornia_image::ops::cast_and_scale(&image, &mut image_f32, 1.0f32 / 255.0f32)?;

    let new_size = ImageSize {
        width: MODEL_IMAGE_SIZE,
        height: MODEL_IMAGE_SIZE,
    };
    let mut resized = Image::<f32, 3, _>::from_size_val(new_size, 0.0f32, CpuAllocator)?;
    kornia::imgproc::resize::resize_native(
        &image_f32,
        &mut resized,
        kornia::imgproc::interpolation::InterpolationMode::Bilinear,
    )?;

    let h = MODEL_IMAGE_SIZE;
    let w = MODEL_IMAGE_SIZE;
    let hwc = resized.as_slice();

    // ImageNet normalization on HWC layout, then HWC -> CHW for NCHW `pixel_values`.
    let mut chw = vec![0.0f32; 3 * h * w];
    for row in 0..h {
        for col in 0..w {
            for c in 0..3 {
                let v = hwc[(row * w + col) * 3 + c];
                let norm = (v - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
                chw[c * h * w + row * w + col] = norm;
            }
        }
    }

    let pixel_values = ort::value::Tensor::from_array(([1usize, 3, h, w], chw))?;

    let mut session = Session::builder()?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(4)?
        .commit_from_file(&args.model_path)?;

    log::info!("model inputs: {:?}", session.inputs().len());

    let t0 = Instant::now();
    let outputs = session.run(ort::inputs!["pixel_values" => pixel_values])?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let (embed_shape, embed_data) = outputs["image_features"].try_extract_tensor::<f32>()?;

    let embeddings = Tensor::<f32, 3, CpuAllocator>::from_shape_vec(
        [
            embed_shape[0] as usize,
            embed_shape[1] as usize,
            embed_shape[2] as usize,
        ],
        embed_data.to_vec(),
        CpuAllocator,
    )?;

    log::info!("embedding tensor shape: {:?}", embeddings.shape);
    log::info!("vision encoder elapsed: {:.2} ms", elapsed_ms);

    println!("image_features shape: {:?}", embed_shape);
    println!("elapsed: {:.2} ms", elapsed_ms);

    Ok(())
}
