require 'rails_helper'

RSpec.describe ModelLoader do
  subject(:loader) { described_class.instance }

  it "segments Japanese text into words" do
    expect(loader.segment("今日はとても嬉しいです！")).to eq("今日 は とても 嬉しい です ！ EOS")
  end

  it "keeps the current era name as one word" do
    expect(loader.segment("令和元年に始まりました。")).to eq("令和 元年 に 始まり まし た 。 EOS")
  end

  it "gives the same words when threads segment at once" do
    texts = [ "今日はとても嬉しいです！", "料理は不味いし、対応も遅かったです。", "すもももももももものうち" ]
    expected = texts.map { |t| loader.segment(t) }

    results = Array.new(6) { |i| Thread.new { Array.new(200) { loader.segment(texts[i % 3]) }.uniq } }.map(&:value)

    results.each_with_index { |r, i| expect(r).to eq([ expected[i % 3] ]) }
  end
end
