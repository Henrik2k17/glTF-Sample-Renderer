//
// This fragment shader defines a reference implementation for Physically Based Shading of
// a microfacet surface material defined by a glTF model.
//
// References:
// [1] Real Shading in Unreal Engine 4
//     http://blog.selfshadow.com/publications/s2013-shading-course/karis/s2013_pbs_epic_notes_v2.pdf
// [2] Physically Based Shading at Disney
//     http://blog.selfshadow.com/publications/s2012-shading-course/burley/s2012_pbs_disney_brdf_notes_v3.pdf
// [3] README.md - Environment Maps
//     https://github.com/KhronosGroup/glTF-WebGL-PBR/#environment-maps
// [4] "An Inexpensive BRDF Model for Physically based Rendering" by Christophe Schlick
//     https://www.cs.virginia.edu/~jdl/bib/appearance/analytic%20models/schlick94b.pdf
// [5] "KHR_materials_clearcoat"
//     https://github.com/KhronosGroup/glTF/tree/master/extensions/2.0/Khronos/KHR_materials_clearcoat

precision highp float;


#include <tonemapping.glsl>
#include <textures.glsl>
#include <functions.glsl>
#include <brdf.glsl>
#include <punctual.glsl>
#include <ibl.glsl>
#include <material_info.glsl>

#ifdef MATERIAL_IRIDESCENCE
#include <iridescence.glsl>
#endif


layout(location = 0) out vec4 g_finalColor;
layout(location = 1) out uint toneMapFlag;

// Inspector highlight: rgb = tint colour, a = blend amount (0 = off)
uniform vec4 u_HighlightColor;

vec3 applyHighlight(vec3 color)
{
    return mix(color, u_HighlightColor.rgb, u_HighlightColor.a);
}


void main()
{
    vec4 baseColor = getBaseColor();
#ifdef MSFS_PARALLAX_WINDOW
    // Base color alpha is the glass: 1 shows the facade, 0 the room behind it
    float msfsGlass = baseColor.a;
#endif

#if ALPHAMODE == ALPHAMODE_OPAQUE
    baseColor.a = 1.0;
#endif
#ifdef MATERIAL_UNLIT
#if ALPHAMODE == ALPHAMODE_MASK
    if (baseColor.a < u_AlphaCutoff)
    {
        discard;
    }
    baseColor.a = 1.0;
#endif
#ifdef TRANSMISSION_PASS
// If used for transmission, we need to invert exposure and tone mapping, so the original color is computed in the general render pass
    g_finalColor = vec4(toneMapInverse(baseColor.rgb), baseColor.a);
    toneMapFlag = 2u;
#else
    g_finalColor = vec4(applyHighlight(baseColor.rgb), baseColor.a);
    toneMapFlag = 1u;
#endif
// PBR Flow. This else goes all the way to the end of the file
#else
    vec3 color = vec3(0);

    vec3 v = normalize(u_Camera - v_Position);
    NormalInfo normalInfo = getNormalInfo(v);
    vec3 n = normalInfo.n;
    vec3 t = normalInfo.t;
    vec3 b = normalInfo.b;

#ifdef MSFS_DECAL_BLEND
    // Diffuse light on the decal's normal and on the flat surface normal; their ratio relights
    // the surface under the decal (see the end of main).
    float msfsLightNormal = 0.0;
    float msfsLightSurface = 0.0;
#endif

#ifdef MSFS_PARALLAX_WINDOW
    vec2 msfsRoomUV = getMsfsParallaxRoomUV(v, normalInfo);
    vec3 msfsRoom = texture(u_MsfsRoomSampler, msfsRoomUV).rgb * u_BaseColorFactor.rgb;
    baseColor.rgb = mix(msfsRoom, baseColor.rgb, msfsGlass);
#if ALPHAMODE != ALPHAMODE_MASK
    baseColor.a = 1.0; // the window is opaque, the room fills it
#endif
#endif

    float NdotV = clampedDot(n, v);
    float TdotV = clampedDot(t, v);
    float BdotV = clampedDot(b, v);

    MaterialInfo materialInfo;
    materialInfo.baseColor = baseColor.rgb;
    
    // The default index of refraction of 1.5 yields a dielectric normal incidence reflectance of 0.04.
    materialInfo.ior = 1.5;
    materialInfo.f0_dielectric = vec3(0.04);
    materialInfo.specularWeight = 1.0;

    // Anything less than 2% is physically impossible and is instead considered to be shadowing. Compare to "Real-Time-Rendering" 4th editon on page 325.
    materialInfo.f90 = vec3(1.0);
    materialInfo.f90_dielectric = materialInfo.f90;

#ifdef MATERIAL_IOR
    materialInfo = getIorInfo(materialInfo);
#endif

#ifdef MATERIAL_METALLICROUGHNESS
    materialInfo = getMetallicRoughnessInfo(materialInfo);
#endif

#ifdef MSFS_SURFACE_EFFECTS
    applyMsfsSurfaceEffects(baseColor.rgb, materialInfo.perceptualRoughness, materialInfo.metallic, n, v);
    materialInfo.baseColor = baseColor.rgb;
#endif

#ifdef MATERIAL_SHEEN
    materialInfo = getSheenInfo(materialInfo);
#endif

#ifdef MATERIAL_CLEARCOAT
    materialInfo = getClearCoatInfo(materialInfo, normalInfo);
#endif

#ifdef MATERIAL_SPECULAR
    materialInfo = getSpecularInfo(materialInfo);
#endif

#ifdef MATERIAL_TRANSMISSION
    materialInfo = getTransmissionInfo(materialInfo);
#endif

#ifdef MATERIAL_VOLUME
    materialInfo = getVolumeInfo(materialInfo);
#endif

#ifdef MATERIAL_IRIDESCENCE
    materialInfo = getIridescenceInfo(materialInfo);
#endif

#ifdef MATERIAL_RETROREFLECTION
    materialInfo = getRetroreflectionInfo(materialInfo);
#endif

#ifdef MATERIAL_DIFFUSE_TRANSMISSION
    materialInfo = getDiffuseTransmissionInfo(materialInfo);
#endif

#ifdef MATERIAL_ANISOTROPY
    materialInfo = getAnisotropyInfo(materialInfo, normalInfo);
#endif

    materialInfo.perceptualRoughness = clamp(materialInfo.perceptualRoughness, 0.0, 1.0);
    materialInfo.metallic = clamp(materialInfo.metallic, 0.0, 1.0);

    // Roughness is authored as perceptual roughness; as is convention,
    // convert to material roughness by squaring the perceptual roughness.
    materialInfo.alphaRoughness = materialInfo.perceptualRoughness * materialInfo.perceptualRoughness;

#ifdef MSFS_F0_FADE
    // MSFS: the dielectric reflectance at normal incidence fades out above roughness 0.5,
    // F0 * (1 - saturate(2r - 1)) (shader pack, ch_compute_illumination)
    materialInfo.f0_dielectric *= 1.0 - clamp(2.0 * materialInfo.perceptualRoughness - 1.0, 0.0, 1.0);
#endif


    // LIGHTING
    vec3 f_specular_dielectric = vec3(0.0);
    vec3 f_specular_metal = vec3(0.0);
    vec3 f_diffuse = vec3(0.0);
    vec3 f_dielectric_brdf_ibl = vec3(0.0);
    vec3 f_metal_brdf_ibl = vec3(0.0);
    vec3 f_emissive = vec3(0.0);
    vec3 clearcoat_brdf = vec3(0.0);
    vec3 f_sheen = vec3(0.0);
    vec3 f_specular_transmission = vec3(0.0);
    vec3 f_diffuse_transmission = vec3(0.0);

    float clearcoatFactor = 0.0;
    vec3 clearcoatFresnel = vec3(0);

    float albedoSheenScaling = 1.0;
    float diffuseTransmissionThickness = 1.0;
    vec3 diffuseTransmissionIBL = vec3(0.0);

#ifdef MATERIAL_IRIDESCENCE
    vec3 iridescenceFresnel_dielectric = evalIridescence(1.0, materialInfo.iridescenceIor, NdotV, materialInfo.iridescenceThickness, materialInfo.f0_dielectric);
    vec3 iridescenceFresnel_metallic = evalIridescence(1.0, materialInfo.iridescenceIor, NdotV, materialInfo.iridescenceThickness, baseColor.rgb);

    if (materialInfo.iridescenceThickness == 0.0) {
        materialInfo.iridescenceFactor = 0.0;
    }
#endif

#ifdef MATERIAL_RETROREFLECTION
    // Reflection of v about n (MRM model). Other extensions that modify the metallic/dielectric
    // BRDF's specular direction or Fresnel color (anisotropy, iridescence) are re-applied below
    // using v_retro, so the retroreflective lobe stays consistent with those extensions instead
    // of silently reverting to the isotropic, non-iridescent base BRDF.
    vec3 v_retro = normalize(reflect(-v, n));
#endif

#ifdef MATERIAL_DIFFUSE_TRANSMISSION
#ifdef MATERIAL_VOLUME
    diffuseTransmissionThickness = materialInfo.thickness *
        (length(vec3(u_ModelMatrix[0].xyz)) + length(vec3(u_ModelMatrix[1].xyz)) + length(vec3(u_ModelMatrix[2].xyz))) / 3.0;
#endif
#endif

#ifdef MATERIAL_VOLUME_SCATTER
    // Used for weighting absorption and scattering
    vec3 singleScatter = multiToSingleScatter();
#endif

#ifdef MATERIAL_CLEARCOAT
    clearcoatFactor = materialInfo.clearcoatFactor;
    clearcoatFresnel = F_Schlick(materialInfo.clearcoatF0, materialInfo.clearcoatF90, clampedDot(materialInfo.clearcoatNormal, v));
#endif

    // Occlusion (applied to the image based lighting below). Read outside the IBL block so the
    // occlusion debug outputs also work without IBL.
    float ao = 1.0;
#if defined(HAS_OCCLUSION_MAP) && !defined(MSFS_OCCLUSION_IS_EXTRA)
    ao = texture(u_OcclusionSampler,  getOcclusionUV()).r;
#endif
#if defined(MSFS_COMP_OCCLUSION) && defined(HAS_METALLIC_ROUGHNESS_MAP)
    // compiled packages: the comp map's red channel holds sqrt(AO), that of a source image AO
    ao = texture(u_MetallicRoughnessSampler, getMetallicRoughnessUV()).r;
#ifndef MSFS_COMP_OCCLUSION_LINEAR
    ao *= ao;
#endif
#endif
#if defined(MSFS_DETAIL_MAP) && defined(MSFS_DETAIL_COMP_MAP)
    ao = applyMsfsDetailComp(vec3(ao, 0.0, 0.0)).r;
#endif
#ifdef MSFS_EXTRA_OCCLUSION_MAP
    // ASOBO_extra_occlusion: a second occlusion map, usually on UV2
    float msfsExtraOcclusion = texture(u_MsfsExtraOcclusionSampler, getTexcoord(u_MsfsExtraOcclusionUVSet)).r;
#if defined(MSFS_OCCLUSION_IS_EXTRA) && !defined(MSFS_EXTRA_OCCLUSION_LINEAR)
    // Compiled packages: the builder stores the extra occlusion map as sqrt(AO) and points the
    // occlusion texture at it too; read once and square, the base occlusion counts as 1
    // (the source's comp map red channel).
    msfsExtraOcclusion *= msfsExtraOcclusion;
#endif
    ao *= msfsExtraOcclusion;
#if DEBUG == DEBUG_MSFS_EXTRA_OCCLUSION
    setMsfsDebug(vec3(msfsExtraOcclusion));
#endif
#endif

    // Calculate lighting contribution from image based lighting source (IBL)

#if defined(USE_IBL) || defined(MATERIAL_TRANSMISSION)

    f_diffuse = getDiffuseLight(n) * baseColor.rgb ;
#ifdef MSFS_DECAL_BLEND
    msfsLightNormal += dot(getDiffuseLight(n), vec3(0.2126, 0.7152, 0.0722));
    msfsLightSurface += dot(getDiffuseLight(normalInfo.ng), vec3(0.2126, 0.7152, 0.0722));
#endif

#ifdef MATERIAL_DIFFUSE_TRANSMISSION
    diffuseTransmissionIBL = getDiffuseLight(-n) * materialInfo.diffuseTransmissionColorFactor;
#ifdef MATERIAL_VOLUME
        diffuseTransmissionIBL = applyVolumeAttenuation(diffuseTransmissionIBL, diffuseTransmissionThickness, materialInfo.attenuationColor, materialInfo.attenuationDistance);
#endif
#ifdef MATERIAL_VOLUME_SCATTER
    diffuseTransmissionIBL *= (1.0 - singleScatter);
#endif
    f_diffuse = mix(f_diffuse, diffuseTransmissionIBL, materialInfo.diffuseTransmissionFactor);
#endif


#if defined(MATERIAL_TRANSMISSION)
    f_specular_transmission = getIBLVolumeRefraction(
        n, v,
        materialInfo.perceptualRoughness,
        baseColor.rgb, v_Position, u_ModelMatrix, u_ViewMatrix, u_ProjectionMatrix,
        materialInfo.ior, materialInfo.thickness, materialInfo.attenuationColor, materialInfo.attenuationDistance, materialInfo.dispersion);
    f_diffuse = mix(f_diffuse, f_specular_transmission, materialInfo.transmissionFactor);
#endif

#ifdef MATERIAL_ANISOTROPY
    f_specular_metal = getIBLRadianceAnisotropy(n, v, materialInfo.perceptualRoughness, materialInfo.anisotropyStrength, materialInfo.anisotropicB);
    f_specular_dielectric = f_specular_metal;
#else
    f_specular_metal = getIBLRadianceGGX(n, v, materialInfo.perceptualRoughness);
    f_specular_dielectric = f_specular_metal;
#endif

    // Calculate fresnel mix for IBL  

    vec3 f_metal_fresnel_ibl = getIBLGGXFresnel(n, v, materialInfo.perceptualRoughness, baseColor.rgb, 1.0);
    f_metal_brdf_ibl = f_metal_fresnel_ibl * f_specular_metal;
 
    vec3 f_dielectric_fresnel_ibl = getIBLGGXFresnel(n, v, materialInfo.perceptualRoughness, materialInfo.f0_dielectric, materialInfo.specularWeight);
    f_dielectric_brdf_ibl = mix(f_diffuse, f_specular_dielectric,  f_dielectric_fresnel_ibl);

#ifdef MATERIAL_IRIDESCENCE
    f_metal_brdf_ibl = mix(f_metal_brdf_ibl, f_specular_metal * iridescenceFresnel_metallic, materialInfo.iridescenceFactor);
    f_dielectric_brdf_ibl = mix(f_dielectric_brdf_ibl, rgb_mix(f_diffuse, f_specular_dielectric, iridescenceFresnel_dielectric), materialInfo.iridescenceFactor);
#endif

#ifdef MATERIAL_RETROREFLECTION
    // Retroreflective variant of the metallic and dielectric BRDFs (MRM model): the specular
    // lobe's view direction is substituted with v_retro. The Fresnel mix weight is unchanged
    // because NdotV is invariant under the v -> v_retro substitution. Anisotropy's bent-normal
    // reflection and iridescence's Fresnel tint are re-applied with v_retro so they compose
    // correctly with retroreflection instead of being silently dropped from the retro lobe.
#ifdef MATERIAL_ANISOTROPY
    vec3 f_specular_retro = getIBLRadianceAnisotropy(n, v_retro, materialInfo.perceptualRoughness, materialInfo.anisotropyStrength, materialInfo.anisotropicB);
#else
    vec3 f_specular_retro = getIBLRadianceGGX(n, v_retro, materialInfo.perceptualRoughness);
#endif
    vec3 f_metal_brdf_retro = f_metal_fresnel_ibl * f_specular_retro;
    vec3 f_dielectric_brdf_retro = mix(f_diffuse, f_specular_retro, f_dielectric_fresnel_ibl);

#ifdef MATERIAL_IRIDESCENCE
    f_metal_brdf_retro = mix(f_metal_brdf_retro, f_specular_retro * iridescenceFresnel_metallic, materialInfo.iridescenceFactor);
    f_dielectric_brdf_retro = mix(f_dielectric_brdf_retro, rgb_mix(f_diffuse, f_specular_retro, iridescenceFresnel_dielectric), materialInfo.iridescenceFactor);
#endif

    f_metal_brdf_ibl = mix(f_metal_brdf_ibl, f_metal_brdf_retro, materialInfo.retroreflectionFactor);
    f_dielectric_brdf_ibl = mix(f_dielectric_brdf_ibl, f_dielectric_brdf_retro, materialInfo.retroreflectionFactor);
#endif


#ifdef MATERIAL_CLEARCOAT
    clearcoat_brdf = getIBLRadianceGGX(materialInfo.clearcoatNormal, v, materialInfo.clearcoatRoughness);
#endif

#ifdef MATERIAL_SHEEN
    f_sheen = getIBLRadianceCharlie(n, v, materialInfo.sheenRoughnessFactor, materialInfo.sheenColorFactor);
    albedoSheenScaling = 1.0 - max3(materialInfo.sheenColorFactor) * albedoSheenScalingLUT(NdotV, materialInfo.sheenRoughnessFactor);
#endif

    color = mix(f_dielectric_brdf_ibl, f_metal_brdf_ibl, materialInfo.metallic);
    color = f_sheen + color * albedoSheenScaling;
    color = mix(color, clearcoat_brdf, clearcoatFactor * clearcoatFresnel);

#if defined(HAS_OCCLUSION_MAP) || defined(MSFS_EXTRA_OCCLUSION_MAP) || defined(MSFS_COMP_OCCLUSION)
#ifdef MSFS_OCCLUSION_STRENGTH
    // ASOBO_occlusion_strength: 0..1 fades the occlusion in, 1..2 darkens towards black
    ao = mix(mix(1.0, ao, clamp(u_OcclusionStrength, 0.0, 1.0)), 0.0, clamp(u_OcclusionStrength - 1.0, 0.0, 1.0));
    color = color * ao;
#else
    color = color * (1.0 + u_OcclusionStrength * (ao - 1.0)); 
#endif
#endif

#endif //end USE_IBL

    f_diffuse = vec3(0.0);
    f_specular_dielectric = vec3(0.0);
    f_specular_metal = vec3(0.0);
    vec3 f_dielectric_brdf = vec3(0.0);
    vec3 f_metal_brdf = vec3(0.0);

#ifdef USE_PUNCTUAL
    for (int i = 0; i < LIGHT_COUNT; ++i)
    {
        Light light = u_Lights[i];

        vec3 pointToLight;
        if (light.type != LightType_Directional)
        {
            pointToLight = light.position - v_Position;
        }
        else
        {
            pointToLight = -light.direction;
        }

        // BSTF
        vec3 l = normalize(pointToLight);   // Direction from surface point to light
        vec3 h = normalize(l + v);          // Direction of the vector between l and v, called halfway vector
        float NdotL = clampedDot(n, l);
        float NdotV = clampedDot(n, v);
        float NdotH = clampedDot(n, h);
        float LdotH = clampedDot(l, h);
        float VdotH = clampedDot(v, h);

        vec3 dielectric_fresnel = F_Schlick(materialInfo.f0_dielectric * materialInfo.specularWeight, materialInfo.f90_dielectric, abs(VdotH));
        vec3 metal_fresnel = F_Schlick(baseColor.rgb, vec3(1.0), abs(VdotH));
        
        vec3 lightIntensity = getLighIntensity(light, pointToLight);
        
        vec3 l_diffuse = lightIntensity * NdotL * BRDF_lambertian(baseColor.rgb);
#ifdef MSFS_DECAL_BLEND
        float msfsIntensity = dot(lightIntensity, vec3(0.2126, 0.7152, 0.0722)) / M_PI;
        msfsLightNormal += msfsIntensity * NdotL;
        msfsLightSurface += msfsIntensity * clampedDot(normalInfo.ng, l);
#endif
        vec3 l_specular_dielectric = vec3(0.0);
        vec3 l_specular_metal = vec3(0.0);
        vec3 l_dielectric_brdf = vec3(0.0);
        vec3 l_metal_brdf = vec3(0.0);
        vec3 l_clearcoat_brdf = vec3(0.0);
        vec3 l_sheen = vec3(0.0);
        float l_albedoSheenScaling = 1.0;
        vec3 l_diffuse_btdf = vec3(0.0);


        
#ifdef MATERIAL_DIFFUSE_TRANSMISSION
        l_diffuse = l_diffuse * (1.0 - materialInfo.diffuseTransmissionFactor);
        if (dot(n, l) < 0.0) {
            float diffuseNdotL = clampedDot(-n, l);
            l_diffuse_btdf = lightIntensity * diffuseNdotL * BRDF_lambertian(materialInfo.diffuseTransmissionColorFactor);

            vec3 l_mirror = normalize(l + 2.0 * n * dot(-l, n)); // Mirror light reflection vector on surface
            float diffuseVdotH = clampedDot(v, normalize(l_mirror + v));
            dielectric_fresnel = F_Schlick(materialInfo.f0_dielectric * materialInfo.specularWeight, materialInfo.f90_dielectric, abs(diffuseVdotH));

#ifdef MATERIAL_VOLUME
            l_diffuse_btdf = applyVolumeAttenuation(l_diffuse_btdf, diffuseTransmissionThickness, materialInfo.attenuationColor, materialInfo.attenuationDistance);
#endif
#ifdef MATERIAL_VOLUME_SCATTER
            l_diffuse_btdf *= (1.0 - singleScatter);
#endif
            l_diffuse += l_diffuse_btdf * materialInfo.diffuseTransmissionFactor;
        }
        
#endif // MATERIAL_DIFFUSE_TRANSMISSION

        // BTDF (Bidirectional Transmittance Distribution Function)
#ifdef MATERIAL_TRANSMISSION
        // If the light ray travels through the geometry, use the point it exits the geometry again.
        // That will change the angle to the light source, if the material refracts the light ray.
        vec3 transmissionRay = getVolumeTransmissionRay(n, v, materialInfo.thickness, materialInfo.ior, u_ModelMatrix);
        pointToLight -= transmissionRay;
        l = normalize(pointToLight);

        vec3 transmittedLight = lightIntensity * getPunctualRadianceTransmission(n, v, l, materialInfo.alphaRoughness, baseColor.rgb, materialInfo.ior);

#ifdef MATERIAL_VOLUME
        transmittedLight = applyVolumeAttenuation(transmittedLight, length(transmissionRay), materialInfo.attenuationColor, materialInfo.attenuationDistance);
#endif
        l_diffuse = mix(l_diffuse, transmittedLight, materialInfo.transmissionFactor);
#endif

        // Calculation of analytical light
        // https://github.com/KhronosGroup/glTF/tree/master/specification/2.0#acknowledgments AppendixB
        vec3 intensity = getLighIntensity(light, pointToLight);

#ifdef MATERIAL_ANISOTROPY
        l_specular_metal = intensity * NdotL * BRDF_specularGGXAnisotropy(materialInfo.alphaRoughness, materialInfo.anisotropyStrength, n, v, l, h, materialInfo.anisotropicT, materialInfo.anisotropicB);
        l_specular_dielectric = l_specular_metal;
#else
        l_specular_metal = intensity * NdotL * BRDF_specularGGX(materialInfo.alphaRoughness, NdotL, NdotV, NdotH);
        l_specular_dielectric = l_specular_metal;
#endif

        l_metal_brdf = metal_fresnel * l_specular_metal;
        l_dielectric_brdf = mix(l_diffuse, l_specular_dielectric, dielectric_fresnel); // Do we need to handle vec3 fresnel here?

#ifdef MATERIAL_IRIDESCENCE
        l_metal_brdf = mix(l_metal_brdf, l_specular_metal * iridescenceFresnel_metallic, materialInfo.iridescenceFactor);
        l_dielectric_brdf = mix(l_dielectric_brdf, rgb_mix(l_diffuse, l_specular_dielectric, iridescenceFresnel_dielectric), materialInfo.iridescenceFactor);
#endif

#ifdef MATERIAL_RETROREFLECTION
        // NdotV_retro == NdotV, so only the half vector (and thus NdotH/VdotH) needs
        // recomputing for the retroreflective specular lobe. Anisotropy and iridescence are
        // re-applied with v_retro/h_retro so they compose correctly with retroreflection
        // instead of being silently dropped from the retro lobe.
        vec3 h_retro = normalize(l + v_retro);
        float NdotH_retro = clampedDot(n, h_retro);
        float VdotH_retro = clampedDot(v_retro, h_retro);

        vec3 dielectric_fresnel_retro = F_Schlick(materialInfo.f0_dielectric * materialInfo.specularWeight, materialInfo.f90_dielectric, abs(VdotH_retro));
        vec3 metal_fresnel_retro = F_Schlick(baseColor.rgb, vec3(1.0), abs(VdotH_retro));

#ifdef MATERIAL_ANISOTROPY
        vec3 l_specular_retro = intensity * NdotL * BRDF_specularGGXAnisotropy(materialInfo.alphaRoughness, materialInfo.anisotropyStrength, n, v_retro, l, h_retro, materialInfo.anisotropicT, materialInfo.anisotropicB);
#else
        vec3 l_specular_retro = intensity * NdotL * BRDF_specularGGX(materialInfo.alphaRoughness, NdotL, NdotV, NdotH_retro);
#endif
        vec3 l_metal_brdf_retro = metal_fresnel_retro * l_specular_retro;
        vec3 l_dielectric_brdf_retro = mix(l_diffuse, l_specular_retro, dielectric_fresnel_retro);

#ifdef MATERIAL_IRIDESCENCE
        l_metal_brdf_retro = mix(l_metal_brdf_retro, l_specular_retro * iridescenceFresnel_metallic, materialInfo.iridescenceFactor);
        l_dielectric_brdf_retro = mix(l_dielectric_brdf_retro, rgb_mix(l_diffuse, l_specular_retro, iridescenceFresnel_dielectric), materialInfo.iridescenceFactor);
#endif

        l_metal_brdf = mix(l_metal_brdf, l_metal_brdf_retro, materialInfo.retroreflectionFactor);
        l_dielectric_brdf = mix(l_dielectric_brdf, l_dielectric_brdf_retro, materialInfo.retroreflectionFactor);
#endif

#ifdef MATERIAL_CLEARCOAT
        l_clearcoat_brdf = intensity * getPunctualRadianceClearCoat(materialInfo.clearcoatNormal, v, l, h, VdotH,
            materialInfo.clearcoatF0, materialInfo.clearcoatF90, materialInfo.clearcoatRoughness);
#endif

#ifdef MATERIAL_SHEEN
        l_sheen = intensity * getPunctualRadianceSheen(materialInfo.sheenColorFactor, materialInfo.sheenRoughnessFactor, NdotL, NdotV, NdotH);
        l_albedoSheenScaling = min(1.0 - max3(materialInfo.sheenColorFactor) * albedoSheenScalingLUT(NdotV, materialInfo.sheenRoughnessFactor),
            1.0 - max3(materialInfo.sheenColorFactor) * albedoSheenScalingLUT(NdotL, materialInfo.sheenRoughnessFactor));
#endif
        
        vec3 l_color = mix(l_dielectric_brdf, l_metal_brdf, materialInfo.metallic);
        l_color = l_sheen + l_color * l_albedoSheenScaling;
        l_color = mix(l_color, l_clearcoat_brdf, clearcoatFactor * clearcoatFresnel);
        color += l_color;
    }
#endif // USE_PUNCTUAL

#ifdef MATERIAL_VOLUME_SCATTER
        // Subsurface scattering is calculated based on fresnel weighted diffuse terms. 
        vec3 l_color = getSubsurfaceScattering(v_Position, u_ProjectionMatrix, materialInfo.attenuationDistance, u_ScatterFramebufferSampler, materialInfo.diffuseTransmissionColorFactor);
        color += l_color * (1.0 - materialInfo.metallic) * (1.0 - clearcoatFactor * clearcoatFresnel) * (1.0 - materialInfo.iridescenceFactor) * (1.0 - materialInfo.transmissionFactor);
#endif // MATERIAL_VOLUME_SCATTER

    f_emissive = u_EmissiveFactor;
#ifdef MATERIAL_EMISSIVE_STRENGTH
    f_emissive *= u_EmissiveStrength;
#endif
#ifdef MSFS_PARALLAX_WINDOW
    // Lit rooms: the emissive map is an atlas like the rooms. As in the Max shader the room
    // also glows faintly.
#ifdef HAS_EMISSIVE_MAP
    f_emissive *= texture(u_EmissiveSampler, msfsRoomUV).rgb;
#endif
    f_emissive = (f_emissive + baseColor.rgb * 0.15) * (1.0 - msfsGlass);
#elif defined(HAS_EMISSIVE_MAP)
    f_emissive *= texture(u_EmissiveSampler, getEmissiveUV()).rgb;
#endif
    f_emissive *= u_EmissiveMultiplier;
#ifdef MSFS_DECAL_BLEND
    vec3 msfsDecalLit = color;
#endif

#if defined(NOT_TRIANGLE) && !defined(HAS_NORMAL_VEC3)
    //Points or Lines with no NORMAL attribute SHOULD be rendered without lighting and instead use the sum of the base color value and the emissive value.
    color = f_emissive + baseColor.rgb;
#else
    color = f_emissive * (1.0 - clearcoatFactor * clearcoatFresnel) + color;
#endif

#if DEBUG == DEBUG_NONE

#if ALPHAMODE == ALPHAMODE_MASK
    // Late discard to avoid sampling artifacts. See https://github.com/KhronosGroup/glTF-Sample-Viewer/issues/267
    if (baseColor.a < u_AlphaCutoff)
    {
        discard;
    }
    baseColor.a = 1.0;
#endif


#ifdef MSFS_DECAL_BLEND
    // ASOBO_material_geometry_decal: the sim blends each surface channel separately. Here the
    // decal's lit color covers the surface by alpha * color factor, and its normal map relights
    // the surface by alpha * normal factor. Premultiplied, blended as src + dst * src.a.
    float msfsColorWeight = baseColor.a * u_MsfsDecalFactors.x;
    float msfsShade = msfsLightSurface > 1e-4 ? msfsLightNormal / msfsLightSurface : 1.0;
    msfsShade = mix(1.0, msfsShade, baseColor.a * u_MsfsDecalFactors.y);
    vec3 msfsEmissive = (color - msfsDecalLit) * baseColor.a * u_MsfsDecalFactors.z;
    g_finalColor = vec4(applyHighlight(msfsDecalLit) * msfsColorWeight + msfsEmissive, (1.0 - msfsColorWeight) * msfsShade);
#else
    g_finalColor = vec4(applyHighlight(color.rgb), baseColor.a);
#endif
    toneMapFlag = 2u;


#else
    // In case of missing data for a debug view, render a checkerboard.
    toneMapFlag = 0u;
    g_finalColor = vec4(1.0);
    {
        float frequency = 0.02;
        float gray = 0.9;

        vec2 v1 = step(0.5, fract(frequency * gl_FragCoord.xy));
        vec2 v2 = step(0.5, vec2(1.0) - fract(frequency * gl_FragCoord.xy));
        g_finalColor.rgb *= gray + v1.x * v1.y + v2.x * v2.y;
    }
#endif

    // Debug views:

    // Generic:
#if DEBUG == DEBUG_UV_0 && defined(HAS_TEXCOORD_0_VEC2)
    g_finalColor.rgb = vec3(v_texcoord_0, 0);
#endif
#if DEBUG == DEBUG_UV_1 && defined(HAS_TEXCOORD_1_VEC2)
    g_finalColor.rgb = vec3(v_texcoord_1, 0);
#endif
#if DEBUG == DEBUG_NORMAL_TEXTURE && defined(HAS_NORMAL_MAP)
    g_finalColor.rgb = (normalInfo.ntex + 1.0) / 2.0;
#endif
#if DEBUG == DEBUG_NORMAL_SHADING
    g_finalColor.rgb = (n + 1.0) / 2.0;
#endif
#if DEBUG == DEBUG_NORMAL_GEOMETRY
    g_finalColor.rgb = (normalInfo.ng + 1.0) / 2.0;
#endif
#if DEBUG == DEBUG_TANGENT
    g_finalColor.rgb = (normalInfo.t + 1.0) / 2.0;
#endif
#if DEBUG == DEBUG_TANGENT_W
    g_finalColor.rgb = vec3((normalInfo.tangentWSign + 1.0) / 2.0);
#endif
#if DEBUG == DEBUG_BITANGENT
    g_finalColor.rgb = (normalInfo.b + 1.0) / 2.0;
#endif
#if DEBUG == DEBUG_ALPHA
    g_finalColor.rgb = vec3(baseColor.a);
#endif
#if DEBUG == DEBUG_OCCLUSION && (defined(HAS_OCCLUSION_MAP) || defined(MSFS_EXTRA_OCCLUSION_MAP) || defined(MSFS_COMP_OCCLUSION))
    g_finalColor.rgb = vec3(ao);
#endif
#if DEBUG == DEBUG_EMISSIVE
    g_finalColor.rgb = linearTosRGB(f_emissive);
#endif


#if DEBUG == DEBUG_METALLIC
    g_finalColor.rgb = vec3(materialInfo.metallic);
#endif
#if DEBUG == DEBUG_ROUGHNESS
    g_finalColor.rgb = vec3(materialInfo.perceptualRoughness);
#endif
#if DEBUG == DEBUG_BASE_COLOR
    g_finalColor.rgb = linearTosRGB(materialInfo.baseColor);
#endif

    // Clearcoat:
#ifdef MATERIAL_CLEARCOAT
#if DEBUG == DEBUG_CLEARCOAT_FACTOR
    g_finalColor.rgb = vec3(materialInfo.clearcoatFactor);
#endif
#if DEBUG == DEBUG_CLEARCOAT_ROUGHNESS
    g_finalColor.rgb = vec3(materialInfo.clearcoatRoughness);
#endif
#if DEBUG == DEBUG_CLEARCOAT_NORMAL
    g_finalColor.rgb = (materialInfo.clearcoatNormal + vec3(1)) / 2.0;
#endif
#endif

    // Sheen:
#ifdef MATERIAL_SHEEN
#if DEBUG == DEBUG_SHEEN_COLOR
    g_finalColor.rgb = materialInfo.sheenColorFactor;
#endif
#if DEBUG == DEBUG_SHEEN_ROUGHNESS
    g_finalColor.rgb = vec3(materialInfo.sheenRoughnessFactor);
#endif
#endif

    // Specular:
#ifdef MATERIAL_SPECULAR
#if DEBUG == DEBUG_SPECULAR_FACTOR
    g_finalColor.rgb = vec3(materialInfo.specularWeight);
#endif

#if DEBUG == DEBUG_SPECULAR_COLOR
vec3 specularTexture = vec3(1.0);
#ifdef HAS_SPECULAR_COLOR_MAP
    specularTexture.rgb = texture(u_SpecularColorSampler, getSpecularColorUV()).rgb;
#endif
    g_finalColor.rgb = u_KHR_materials_specular_specularColorFactor * specularTexture.rgb;
#endif
#endif

    // Transmission, Volume:
#ifdef MATERIAL_TRANSMISSION
#if DEBUG == DEBUG_TRANSMISSION_FACTOR
    g_finalColor.rgb = vec3(materialInfo.transmissionFactor);
#endif
#endif
#ifdef MATERIAL_VOLUME
#if DEBUG == DEBUG_VOLUME_THICKNESS
    g_finalColor.rgb = vec3(materialInfo.thickness / u_ThicknessFactor);
#endif
#endif

    // Iridescence:
#ifdef MATERIAL_IRIDESCENCE
#if DEBUG == DEBUG_IRIDESCENCE_FACTOR
    g_finalColor.rgb = vec3(materialInfo.iridescenceFactor);
#endif
#if DEBUG == DEBUG_IRIDESCENCE_THICKNESS
    g_finalColor.rgb = vec3(materialInfo.iridescenceThickness / 1200.0);
#endif
#endif

    // Retroreflection:
#ifdef MATERIAL_RETROREFLECTION
#if DEBUG == DEBUG_RETROREFLECTION_FACTOR
    g_finalColor.rgb = vec3(materialInfo.retroreflectionFactor);
#endif
#endif

    // Anisotropy:
#ifdef MATERIAL_ANISOTROPY
#if DEBUG == DEBUG_ANISOTROPIC_STRENGTH
    g_finalColor.rgb = vec3(materialInfo.anisotropyStrength);
#endif
#if DEBUG == DEBUG_ANISOTROPIC_DIRECTION
    vec2 direction = vec2(1.0, 0.0);
#ifdef HAS_ANISOTROPY_MAP
    direction = texture(u_AnisotropySampler, getAnisotropyUV()).xy;
    direction = direction * 2.0 - vec2(1.0); // [0, 1] -> [-1, 1]
#endif
    vec2 directionRotation = u_Anisotropy.xy; // cos(theta), sin(theta)
    mat2 rotationMatrix = mat2(directionRotation.x, directionRotation.y, -directionRotation.y, directionRotation.x);
    direction = (direction + vec2(1.0)) * 0.5; // [-1, 1] -> [0, 1]

    g_finalColor.rgb = vec3(direction, 0.0);
#endif
#endif

    // MSFS:
#if DEBUG == DEBUG_MSFS_UV0_TILED
    g_finalColor.rgb = vec3(fract(v_texcoord_0), 0.0);
#endif
#if DEBUG == DEBUG_MSFS_DRAW_ORDER
    {
        // 0 = no draw order (grey); higher orders cycle through distinct hues
        const vec3 palette[8] = vec3[8](vec3(0.9, 0.2, 0.2), vec3(0.95, 0.6, 0.1), vec3(0.9, 0.9, 0.2), vec3(0.3, 0.85, 0.3),
            vec3(0.2, 0.8, 0.9), vec3(0.25, 0.4, 0.95), vec3(0.65, 0.3, 0.95), vec3(0.95, 0.4, 0.75));
        vec3 orderColor = u_MsfsDrawOrder <= 0 ? vec3(0.45) : palette[(u_MsfsDrawOrder - 1) % 8];
        g_finalColor.rgb = orderColor * (0.6 + 0.4 * clampedDot(n, v));
    }
#endif
    // Decal channels composite: other surfaces are the neutral base (black / mid grey) and each
    // decal blends over it by its coverage, so stacked decals all show.
#if DEBUG == DEBUG_MSFS_DECAL_WEIGHTS
#ifdef MSFS_DECAL_BLEND
    {
        vec2 weights = baseColor.a * u_MsfsDecalFactors.xy;
        g_finalColor = vec4(weights, 0.0, max(weights.x, weights.y));
    }
#else
    g_finalColor = vec4(0.0, 0.0, 0.0, 1.0);
#endif
#endif
#if DEBUG == DEBUG_MSFS_DECAL_RELIGHT
#ifdef MSFS_DECAL_BLEND
    // 0.5 = unchanged, brighter/darker where the decal normal map relights the surface
    g_finalColor = vec4(vec3(0.5 * (msfsLightSurface > 1e-4 ? msfsLightNormal / msfsLightSurface : 1.0)), baseColor.a * u_MsfsDecalFactors.y);
#else
    g_finalColor = vec4(vec3(0.5), 1.0);
#endif
#endif
#ifdef MSFS_PARALLAX_WINDOW
#if DEBUG == DEBUG_MSFS_PARALLAX
    g_finalColor.rgb = vec3(fract(msfsRoomUV * u_MsfsParallax.w), msfsGlass);
#endif
#endif
    if (msfsDebugSet)
    {
        g_finalColor.rgb = msfsDebugValue;
    }
#if defined(MSFS_DECAL_BLEND) && DEBUG >= DEBUG_MSFS_UV0_TILED && DEBUG <= DEBUG_MSFS_DRAW_ORDER && DEBUG != DEBUG_MSFS_DECAL_WEIGHTS && DEBUG != DEBUG_MSFS_DECAL_RELIGHT && DEBUG != DEBUG_MSFS_DRAW_ORDER && DEBUG != DEBUG_MSFS_UV0_TILED
    // A decal without data for this MSFS channel must not hide the surface below it
    if (!msfsDebugSet)
    {
        g_finalColor.a = 0.0;
    }
#endif

    // Diffuse Transmission:
#ifdef MATERIAL_DIFFUSE_TRANSMISSION
#if DEBUG == DEBUG_DIFFUSE_TRANSMISSION_FACTOR
    g_finalColor.rgb = linearTosRGB(vec3(materialInfo.diffuseTransmissionFactor));
#endif
#if DEBUG == DEBUG_DIFFUSE_TRANSMISSION_COLOR_FACTOR
    g_finalColor.rgb = linearTosRGB(materialInfo.diffuseTransmissionColorFactor);
#endif

#ifdef MATERIAL_VOLUME_SCATTER
#if DEBUG == DEBUG_VOLUME_SCATTER_MULTI_SCATTER_COLOR
    g_finalColor.rgb = u_MultiScatterColor;
#endif
#if DEBUG == DEBUG_VOLUME_SCATTER_SINGLE_SCATTER_COLOR
    g_finalColor.rgb = singleScatter;
#endif
#endif

#endif
#endif
}
