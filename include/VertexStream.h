#pragma once

#include "DataStream.h"

namespace ZF
{
namespace RHI
{

// Convenience aliases for domain-specific usage.
using VertexStream = ZF::Container::DataStream;
using VertexStreamLayout = ZF::Container::DataStreamLayout;

// Semantic identifiers for common vertex attribute streams.
namespace VertexSemantic
{
    constexpr const char *Position = "POSITION";
    constexpr const char *Normal = "NORMAL";
    constexpr const char *Color = "COLOR";
    constexpr const char *TexCoord = "COORD";
    constexpr const char *Index = "INDEX";
} // namespace VertexSemantic

} // namespace RHI
} // namespace ZF
