//! Backend-independent compatibility rules for texture views, samplers, and
//! render targets.
//!
//! The GPU backends own the final driver capability query, but a combination
//! should be rejected while the descriptor is still being assembled. These
//! checks keep the public [`crate::TextureViewDesc`], [`crate::SamplerDesc`],
//! and [`crate::RenderPipelineDesc`] APIs unchanged and give callers a
//! deterministic error instead of a backend-specific creation panic or a black
//! sampled result.

use crate::{
    ColorTargetState, CompareFunction, RenderPipelineDesc, SamplerDesc, TexelAspects,
    TextureFormat, TextureUsage, TextureViewDesc,
};
use std::fmt;

/// The texel interpretation requested by a texture view.
///
/// This is derived from the view format rather than the original texture
/// format because a mutable depth/stencil image can expose its depth and
/// stencil aspects through different views.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureSampleKind {
    /// Color, normalized integer, float, or compressed color data.
    Color,
    /// A depth-only aspect.
    Depth,
    /// A stencil-only aspect.
    Stencil,
    /// A combined depth/stencil format viewed as one texel format.
    DepthStencil,
}

impl TextureFormat {
    /// Classify the sampling role of this format's primary aspect.
    pub const fn sample_kind(self) -> TextureSampleKind {
        match self {
            Self::Depth16Unorm | Self::Depth32Float => TextureSampleKind::Depth,
            Self::Stencil8Uint => TextureSampleKind::Stencil,
            Self::Depth32FloatStencil8Uint => TextureSampleKind::DepthStencil,
            _ => TextureSampleKind::Color,
        }
    }

    /// Whether `view` can alias a texture created with `texture`.
    ///
    /// Blade creates `Depth32FloatStencil8Uint` images with mutable format so
    /// their depth and stencil aspects can be viewed separately. Every other
    /// view currently uses the same format as its backing texture. The
    /// backends still perform their native format-capability checks.
    pub fn view_compatible_with(self, view: Self) -> bool {
        if self == view {
            return true;
        }

        matches!(
            (self, view),
            (
                Self::Depth32FloatStencil8Uint,
                Self::Depth32Float | Self::Stencil8Uint
            )
        )
    }

    /// Whether a comparison sampler can be attached to a view of this format.
    pub fn supports_comparison_sampling(self) -> bool {
        self.aspects().contains(TexelAspects::DEPTH)
    }
}

/// An incompatible texture/view/sampler/render-use combination.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TextureCompatibilityError {
    /// The view format cannot reinterpret the backing texture format.
    ViewFormatMismatch {
        texture_format: TextureFormat,
        view_format: TextureFormat,
    },
    /// A comparison sampler was paired with a non-depth view.
    ComparisonSamplerRequiresDepth {
        view_format: TextureFormat,
        compare: CompareFunction,
    },
    /// A color render target pipeline state received a depth/stencil format.
    ColorTargetFormatNotColor { format: TextureFormat },
    /// A depth/stencil pipeline state received a color format.
    DepthStencilFormatNotDepthStencil { format: TextureFormat },
    /// A requested usage is not valid for the format's aspect class.
    UsageIncompatibleWithFormat {
        format: TextureFormat,
        usage: TextureUsage,
        reason: &'static str,
    },
}

impl fmt::Display for TextureCompatibilityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::ViewFormatMismatch {
                texture_format,
                view_format,
            } => write!(
                f,
                "texture view format {view_format:?} is not compatible with backing texture \
                 format {texture_format:?}; use the same format or a supported depth/stencil \
                 aspect view"
            ),
            Self::ComparisonSamplerRequiresDepth {
                view_format,
                compare,
            } => write!(
                f,
                "comparison sampler {compare:?} requires a depth view, but the texture view \
                 uses {view_format:?}; use a depth format with sampler_comparison in the shader \
                 or remove SamplerDesc::compare"
            ),
            Self::ColorTargetFormatNotColor { format } => write!(
                f,
                "color render target format {format:?} is not a color format"
            ),
            Self::DepthStencilFormatNotDepthStencil { format } => write!(
                f,
                "depth/stencil render target format {format:?} does not contain a depth or \
                 stencil aspect"
            ),
            Self::UsageIncompatibleWithFormat {
                format,
                usage,
                reason,
            } => write!(
                f,
                "texture format {format:?} does not support usage {usage:?}: {reason}"
            ),
        }
    }
}

impl std::error::Error for TextureCompatibilityError {}

/// Check the format relationship between a texture and its view.
pub fn check_view_format(
    texture_format: TextureFormat,
    view_format: TextureFormat,
) -> Result<(), TextureCompatibilityError> {
    if texture_format.view_compatible_with(view_format) {
        Ok(())
    } else {
        Err(TextureCompatibilityError::ViewFormatMismatch {
            texture_format,
            view_format,
        })
    }
}

/// Check that a sampler's sampling kind matches the view format it samples.
pub fn check_sampler_for_view(
    view_format: TextureFormat,
    sampler: &SamplerDesc<'_>,
) -> Result<(), TextureCompatibilityError> {
    if let Some(compare) = sampler.compare
        && !view_format.supports_comparison_sampling()
    {
        return Err(TextureCompatibilityError::ComparisonSamplerRequiresDepth {
            view_format,
            compare,
        });
    }
    Ok(())
}

/// Check the static relationship between a format and requested texture usage.
///
/// Device-specific feature support is checked by each backend through its
/// native format-property query.
pub fn check_usage_for_format(
    format: TextureFormat,
    usage: TextureUsage,
) -> Result<(), TextureCompatibilityError> {
    let aspects = format.aspects();

    if usage.contains(TextureUsage::TARGET)
        && !aspects.contains(TexelAspects::COLOR)
        && !aspects.intersects(TexelAspects::DEPTH | TexelAspects::STENCIL)
    {
        return Err(TextureCompatibilityError::UsageIncompatibleWithFormat {
            format,
            usage,
            reason: "the format has neither color nor depth/stencil aspects",
        });
    }

    if usage.contains(TextureUsage::STORAGE)
        && aspects.intersects(TexelAspects::DEPTH | TexelAspects::STENCIL)
    {
        return Err(TextureCompatibilityError::UsageIncompatibleWithFormat {
            format,
            usage,
            reason: "Blade does not expose depth/stencil formats as storage images",
        });
    }

    Ok(())
}

/// Validate color-target format roles.
pub fn validate_color_targets(
    targets: &[ColorTargetState],
) -> Result<(), TextureCompatibilityError> {
    for target in targets {
        if !target.format.aspects().contains(TexelAspects::COLOR) {
            return Err(TextureCompatibilityError::ColorTargetFormatNotColor {
                format: target.format,
            });
        }
    }
    Ok(())
}

/// Validate a depth/stencil pipeline state format role.
pub fn validate_depth_stencil_format(
    format: TextureFormat,
) -> Result<(), TextureCompatibilityError> {
    if !format
        .aspects()
        .intersects(TexelAspects::DEPTH | TexelAspects::STENCIL)
    {
        return Err(TextureCompatibilityError::DepthStencilFormatNotDepthStencil { format });
    }
    Ok(())
}

/// Validate the format roles declared by a render pipeline.
///
/// The actual render-target views are supplied to the command encoder; keeping
/// the pipeline's declared formats in the same color/depth family prevents a
/// pipeline from being created for an impossible attachment combination.
pub fn validate_render_pipeline_desc(
    desc: &RenderPipelineDesc<'_>,
) -> Result<(), TextureCompatibilityError> {
    validate_color_targets(desc.color_targets)?;
    if let Some(depth_stencil) = desc.depth_stencil.as_ref() {
        validate_depth_stencil_format(depth_stencil.format)?;
    }
    Ok(())
}

/// Validate the complete descriptor triple used by the acceptance path.
///
/// `usage` is the backing texture's [`crate::TextureDesc::usage`], while
/// `view` is the descriptor passed to
/// [`crate::Context::create_texture_view`]. `sampler` is optional because a
/// texture can be transferred or used as a storage image without a sampler.
pub fn check_texture_combination(
    texture_format: TextureFormat,
    usage: TextureUsage,
    view: &TextureViewDesc<'_>,
    sampler: Option<&SamplerDesc<'_>>,
) -> Result<(), TextureCompatibilityError> {
    check_view_format(texture_format, view.format)?;
    check_usage_for_format(texture_format, usage)?;
    if let Some(sampler) = sampler {
        check_sampler_for_view(view.format, sampler)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(format: TextureFormat) -> TextureViewDesc<'static> {
        static SUBRESOURCES: crate::TextureSubresources = crate::TextureSubresources {
            base_mip_level: 0,
            mip_level_count: None,
            base_array_layer: 0,
            array_layer_count: None,
        };
        TextureViewDesc {
            name: "test-view",
            format,
            dimension: crate::ViewDimension::D2,
            subresources: &SUBRESOURCES,
        }
    }

    fn comparison_sampler() -> SamplerDesc<'static> {
        SamplerDesc {
            compare: Some(CompareFunction::Less),
            ..Default::default()
        }
    }

    #[test]
    fn fixed_rgba8_combination_is_compatible() {
        let format = TextureFormat::Rgba8Unorm;
        let ordinary_sampler = SamplerDesc::default();
        let usage = TextureUsage::COPY | TextureUsage::RESOURCE | TextureUsage::TARGET;

        check_view_format(format, format).unwrap();
        check_sampler_for_view(format, &ordinary_sampler).unwrap();
        check_usage_for_format(format, usage).unwrap();
        check_texture_combination(format, usage, &view(format), Some(&ordinary_sampler)).unwrap();
    }

    #[test]
    fn depth_comparison_combination_is_compatible() {
        let format = TextureFormat::Depth32Float;
        let sampler = comparison_sampler();
        let usage = TextureUsage::TARGET | TextureUsage::RESOURCE;

        check_view_format(format, format).unwrap();
        check_sampler_for_view(format, &sampler).unwrap();
        check_texture_combination(format, usage, &view(format), Some(&sampler)).unwrap();
    }

    #[test]
    fn depth_stencil_aspect_views_are_compatible() {
        let backing = TextureFormat::Depth32FloatStencil8Uint;
        check_view_format(backing, TextureFormat::Depth32Float).unwrap();
        check_view_format(backing, TextureFormat::Stencil8Uint).unwrap();
        check_view_format(backing, backing).unwrap();

        assert!(check_view_format(backing, TextureFormat::Rgba8Unorm).is_err());
        assert!(check_view_format(TextureFormat::Rgba8Unorm, TextureFormat::R32Float).is_err());
    }

    #[test]
    fn comparison_sampler_rejects_color_view() {
        let error = check_sampler_for_view(TextureFormat::Rgba8Unorm, &comparison_sampler())
            .expect_err("color formats cannot use comparison sampling");
        assert!(matches!(
            error,
            TextureCompatibilityError::ComparisonSamplerRequiresDepth { .. }
        ));
        assert!(error.to_string().contains("comparison sampler"));
    }

    #[test]
    fn pipeline_declarations_reject_cross_family_formats() {
        let bad_color_targets = [ColorTargetState::from(TextureFormat::Depth32Float)];
        assert!(validate_color_targets(&bad_color_targets).is_err());
        assert!(
            validate_color_targets(&[ColorTargetState::from(TextureFormat::Rgba8Unorm)]).is_ok()
        );

        assert!(validate_depth_stencil_format(TextureFormat::Rgba8Unorm).is_err());
        assert!(validate_depth_stencil_format(TextureFormat::Depth32Float).is_ok());
        assert!(validate_depth_stencil_format(TextureFormat::Stencil8Uint).is_ok());
    }
}
