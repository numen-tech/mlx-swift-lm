// Copyright © 2026 Numen Technologies

import Foundation
import MLXCXGrammar
import Testing

/// Fork patches (numen-tech/gemma4-qat#3739): a grammar takes the values its schema
/// allows, and no others.
@Suite
struct AllowedValueTests {

    /// Texts the schema allows, and texts it refuses.
    /// `schema` is a JSON Schema, or a grammar that begins with `root`.
    private static let rows: [(schema: String, allowed: [String], refused: [String])] = [
        // One whole bound of a number: the bound's own integer with a fraction, the numbers next to
        // zero, more than six decimals, and an exponent that moves away from the bound.
        (
            #"{"type":"number","minimum":0}"#,
            ["0", "0.0", "0.45", "0.00000012", "1e-7", "2.5E+3", "12"], ["-1", "-0.45", "01"]
        ),
        (
            #"{"type":"number","minimum":1}"#, ["1", "1.5", "2", "10", "3e2"],
            ["0", "0.99", "1e-1"]
        ),
        (
            #"{"type":"number","minimum":10}"#, ["10", "10.0", "10.5", "11.25", "100", "12e1"],
            ["9.99", "1", "0", "10e-1", "-10"]
        ),
        (#"{"type":"number","maximum":0}"#, ["0", "0.0", "-0.45", "-3e2", "-7"], ["0.01", "1"]),
        (
            #"{"type":"number","maximum":60}"#,
            ["60", "60.0", "59.9999999", "0.5", "-0.45", "-1000", "5e-3"],
            ["60.1", "61", "6e2", "-1e2e-3"]
        ),
        // States joined for two reasons at once: every number passed a maximum from 1000 on.
        (
            #"{"type":"number","maximum":1000}"#, ["1000", "999.5", "7"],
            ["1000.5", "1001", "5000", "12000"]
        ),
        (
            #"{"type":"number","maximum":6750}"#, ["6750", "6749.9", "12"],
            ["6750.1", "6752", "9000"]
        ),
        (#"{"type":"integer","maximum":6750}"#, ["6750", "0", "-3"], ["6751", "9000", "67500"]),
        (
            #"{"enum":["aa","b","bacc"]}"#, [#""aa""#, #""b""#, #""bacc""#],
            [#""aaacc""#, #""baa""#]
        ),
        // The start is also reached by the empty text: the letter before "cd" was skipped.
        (#"root ::= [a-z]* [a-z] "c" "d""#, ["acd", "xyzcd"], ["cd", "d"]),
    ]

    @Test
    func testAGrammarTakesWhatItsSchemaAllows() throws {
        let tokens = ["</s>"] + (0x20 ... 0x7E).map { String(UnicodeScalar(UInt8($0))) }
        let pointers = tokens.map { strdup($0) }
        defer { pointers.forEach { free($0) } }
        var info: OpaquePointer?
        let stopTokens: [Int32] = [0]
        #expect(
            xg_tokenizer_info_new(
                pointers.map { UnsafePointer($0) }, tokens.count, XG_VOCAB_TYPE_RAW, stopTokens,
                stopTokens.count, &info) == XG_OK)
        defer { xg_tokenizer_info_free(info) }
        var compiler: OpaquePointer?
        #expect(xg_grammar_compiler_new(info, &compiler) == XG_OK)
        defer { xg_grammar_compiler_free(compiler) }

        for row in Self.rows {
            var compiled: OpaquePointer?
            let status =
                row.schema.hasPrefix("root")
                ? xg_compile_grammar_from_ebnf(compiler, row.schema, "root", &compiled)
                : xg_compile_json_schema(compiler, row.schema, &compiled)
            #expect(status == XG_OK, "\(row.schema)")
            defer { xg_compiled_grammar_free(compiled) }
            for (texts, isAllowed) in [(row.allowed, true), (row.refused, false)] {
                for text in texts {
                    var matcher: OpaquePointer?
                    #expect(xg_matcher_new(compiled, &matcher) == XG_OK)
                    defer { xg_matcher_free(matcher) }
                    // The whole text, then the stop token.
                    let ids = text.utf8.map { Int32($0) - 0x1F } + [0]
                    let isTaken = ids.allSatisfy { xg_matcher_accept_token(matcher, $0) == XG_OK }
                    #expect(isTaken == isAllowed, "\(row.schema): \(text)")
                }
            }
        }
    }
}
