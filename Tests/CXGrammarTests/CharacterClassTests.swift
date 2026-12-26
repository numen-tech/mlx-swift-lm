// Copyright © 2026 Numen Technologies

import Foundation
import MLXCXGrammar
import Testing

/// Fork patch (numen-tech/gemma4-qat#3580): a character class's bounds are code points. Cut to their
/// low byte, `[一-龥]` (U+4E00 to U+9FA5) is 0x00 to 0xA5, which takes every ASCII character.
@Suite
struct CharacterClassTests {

    private static func value(_ pattern: String) -> String {
        #"{"type":"string","pattern":"\#(pattern)"}"#
    }

    private static func key(_ pattern: String) -> String {
        #"{"type":"object","patternProperties":{"\#(pattern)":{"type":"null"}},"additionalProperties":false}"#
    }

    /// The text already written, and the tokens that may and may not follow it: the mask and the
    /// matcher must both say so. A class after a group is judged where a token spans the two, by the
    /// lookahead that builds the mask; the class of a long key is judged by the matcher too.
    ///
    /// `陈` and `하` begin with the same byte as the last character of their class. `<E9>` is that
    /// byte alone: a model may write a character in pieces. The low bytes of `[à-ſ]` are E0 to 7F, no
    /// range at all, which read past the end of an empty list.
    private static let rows:
        [(schema: String, written: [String], allowed: [String], refused: [String])] = [
            (value("^(Mr|Ms)[一-龥]{1,20}$"), ["\""], ["Mr", "Mr王"], ["Mrs", "Mr0", "Mr\"", "Mrя"]),
            (value("^(Mr|Ms)[а-я]{1,20}$"), ["\""], ["Mr", "Mrя"], ["Mrs", "Mr0", "Mr\"", "Mr王"]),
            (value("^(Mr|Ms)[a-z一-龥]{1,20}$"), ["\""], ["Mrs", "Mr王"], ["Mr0", "Mr\"", "Mrя"]),
            (key("^[一-龥]{1,200}$"), ["{", "\""], ["王", "王五"], ["s", "0", "Mr", "я", "s王"]),
            (key("^[а-я]{1,200}$"), ["{", "\""], ["я", "яя"], ["s", "0", "Mr", "王"]),
            (key("^[a-z一-龥]{1,200}$"), ["{", "\""], ["s", "王", "s王"], ["0", "Mr", "я"]),
            (value("^[一-龥]{1,20}$"), ["\""], ["王", "陈"], ["s", "龦"]),
            (value("^[가-힣]{1,20}$"), ["\""], ["하"], ["s", "陈"]),
            (value("^(Mr|Ms)[一-龥]{1,200}$"), ["\"", "Mr", "<E9>"], ["<99>"], ["s", "王", "<E9>"]),
            (
                value("^(Mr|Ms)[a-z一-龥]{1,200}$"), ["\"", "Mr", "<E9>"], ["<99>"],
                ["s", "王", "<E9>"]
            ),
            (
                value("^(Mr|Ms)[a-z一-龥]{1,200}$"), ["\"", "Mr", "<E4>"], ["<B8>"],
                ["<81>", "s", "王"]
            ),
            (key("^[a-z一-龥]{1,200}$"), ["{", "\"", "<E9>"], ["<99>"], ["s", "王", "<E9>"]),
            (value("^(Mr|Ms)[à-ſ]{1,200}$"), ["\"", "Mr"], ["é"], ["s", "0", "я"]),
        ]

    private static let tokens = [
        "</s>", "{", "\"", "s", "0", "я", "王", "Mr", "Mrs", "Mr0", "Mr\"", "Mr王", "Mrя", "яя", "王五",
        "s王", "陈", "龦", "하", "é", "<E9>", "<99>", "<E4>", "<B8>", "<81>",
    ]

    @Test
    func testAClassBeyondASCIIComparesWholeCodePoints() throws {
        let words = Self.tokens.map { token in
            token.wholeMatch(of: /<([0-9A-F]{2})>/).map {
                [CChar(bitPattern: UInt8($0.1, radix: 16)!), 0]
            } ?? Array(token.utf8CString)
        }
        var info: OpaquePointer?
        let pointers = words.map { word in
            let copy = UnsafeMutablePointer<CChar>.allocate(capacity: word.count)
            copy.initialize(from: word, count: word.count)
            return copy
        }
        defer { pointers.forEach { $0.deallocate() } }
        let stopTokens: [Int32] = [0]
        #expect(
            xg_tokenizer_info_new(
                pointers.map { UnsafePointer($0) }, words.count, XG_VOCAB_TYPE_RAW, stopTokens,
                stopTokens.count, &info) == XG_OK)
        defer { xg_tokenizer_info_free(info) }
        var compiler: OpaquePointer?
        #expect(xg_grammar_compiler_new(info, &compiler) == XG_OK)
        defer { xg_grammar_compiler_free(compiler) }

        for row in Self.rows {
            var compiled: OpaquePointer?
            #expect(xg_compile_json_schema(compiler, row.schema, &compiled) == XG_OK)
            defer { xg_compiled_grammar_free(compiled) }
            var matcher: OpaquePointer?
            #expect(xg_matcher_new(compiled, &matcher) == XG_OK)
            defer { xg_matcher_free(matcher) }
            for text in row.written {
                let token = try #require(Self.tokens.firstIndex(of: text))
                #expect(xg_matcher_accept_token(matcher, Int32(token)) == XG_OK, "\(row.schema)")
            }

            var mask = [Int32](repeating: 0, count: Int(xg_bitmask_size(Int32(words.count))))
            var needsApply: Int32 = 0
            #expect(
                xg_matcher_fill_next_token_bitmask(
                    matcher, &mask, mask.count, Int32(words.count), &needsApply) == XG_OK)
            for (texts, isAllowed) in [(row.allowed, true), (row.refused, false)] {
                for text in texts {
                    let token = try #require(Self.tokens.firstIndex(of: text))
                    let isOffered = mask[token / 32] >> Int32(token % 32) & 1 == 1
                    #expect(isOffered == isAllowed, "\(row.schema): the mask on \(text)")
                    let isTaken = xg_matcher_accept_token(matcher, Int32(token)) == XG_OK
                    #expect(isTaken == isAllowed, "\(row.schema): the matcher on \(text)")
                    if isTaken { #expect(xg_matcher_rollback(matcher, 1) == XG_OK) }
                }
            }
        }
    }
}
